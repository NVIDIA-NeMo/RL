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
source $SCRIPT_DIR/common.env

# ===== BEGIN CONFIG =====
NUM_NODES=1
GPUS_PER_NODE=8
STEPS_PER_RUN=10
MAX_STEPS=5
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))  # Round up
# Five steps on Qwen3-0.6B (1n8g) cover a refit with requests in flight,
# dynamic-sampling zero-variance filtering, and a checkpoint save through the
# finalizer (save_period=3).
NUM_MINUTES=60
# ===== END CONFIG =====

exit_if_max_steps_reached

cd $PROJECT_ROOT

# Prepare the NeMo-Gym math_with_judge (OpenMathReasoning) taskset. math_with_judge
# downloads from the HF repo nvidia/Nemotron-RL-math-OpenMathReasoning, so CI can
# materialize it; the recipe reads the train rows written here.
cd 3rdparty/Gym-workspace/Gym
if [[ ! -f env.yaml ]]; then
    if [[ -z "${HF_TOKEN:-}" ]]; then
        echo "[ERROR] HF_TOKEN is not set"
        exit 1
    fi
    echo "hf_token: $HF_TOKEN" >> env.yaml
fi
uv run ng_prepare_data "+config_paths=[resources_servers/math_with_judge/configs/math_with_judge.yaml]" \
    +output_dirpath=data/math_with_judge \
    +mode=train_preparation \
    +should_download=true \
    +data_source=huggingface
cd -

# Token capture is only wired up on the SingleController path.
uv run examples/run_single_controller.py \
    --config $CONFIG_PATH \
    grpo.max_num_steps=$MAX_STEPS \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name=$EXP_NAME \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    checkpointing.enabled=True \
    checkpointing.checkpoint_dir=$CKPT_DIR \
    checkpointing.save_period=3 \
    $@ \
    2>&1 | tee $RUN_LOG

assert_not_grep 'finalize: rollout .* rejected ' "$RUN_LOG" "Token-capture finalizer rejected a rollout"

uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

# Dynamic-sampling, token-capture finalizer, and checkpointing health gates for
# the in_order DAPO token-capture nightly. No max(total_step_time) gate because
# save_period=3 bundles a checkpoint write into one step; median excludes it.
uv run tests/check_metrics.py $JSON_METRICS \
    "len(data[\"train/loss\"]) == $MAX_STEPS" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/token_mult_prob_error"])' \
    'median(data["train/token_mult_prob_error"]) < 1.03' \
    'max(data["train/token_mult_prob_error"]) < 1.05' \
    'median(data["train/unfiltered_reward"]) > 0.03' \
    'max(data["train/finalize/invalid_row_rate"]) == 0' \
    'max(data["train/finalize/capture_poisoned_rollouts"]) == 0' \
    'max(data["rollout/zero_variance_groups_total"]) >= 20' \
    'min(data["train/skipped_step"]) == max(data["train/skipped_step"]) == 0' \
    'min(data["train/dropped_prompt_groups"]) == max(data["train/dropped_prompt_groups"]) == 0' \
    'median(data["timing/train/total_step_time"]) < 300'

# Clean up checkpoint directory after successful run to save space.
rm -rf "$CKPT_DIR"
