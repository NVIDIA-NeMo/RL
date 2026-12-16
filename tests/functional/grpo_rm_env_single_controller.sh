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

# SingleController sibling of grpo_rm_env.sh: GRPO rewarded by a reward-model
# environment (env.reward_model) on the native (non-Gym) rollout path.
#
# Same workload and 2-GPU layout as the legacy test: training and generation share
# one GPU (SC colocates only Megatron generation, so that replaces colocated vLLM)
# and the reward model gets the other. SC trains one optimizer step per rollout
# batch, so the global batch is the full 2x4 rollout instead of two minibatches
# of 4.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath $SCRIPT_DIR/../..)
# Mark the current repo as safe, since wandb fetches metadata about the repo
git config --global --add safe.directory $PROJECT_ROOT

set -eou pipefail

EXP_NAME=${EXP_NAME:-$(basename $0 .sh)}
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
    --config examples/configs/grpo_rm_1B_megatron_single_controller.yaml \
    policy.model_name=Qwen/Qwen2.5-1.5B \
    grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 \
    grpo.max_num_steps=2 \
    policy.train_global_batch_size=8 \
    policy.train_micro_batch_size=1 \
    cluster.gpus_per_node=2 \
    cluster.num_nodes=1 \
    env.reward_model.model_name=Skywork/Skywork-Reward-V2-Qwen3-0.6B \
    env.reward_model.resources.gpus_per_node=1 \
    env.reward_model.resources.num_nodes=1 \
    async_rl.sampler.name=in_order \
    async_rl.sampler.max_lookahead_versions=0 \
    async_rl.min_groups_for_streaming_train=2 \
    async_rl.max_inflight_prompts=2 \
    async_rl.max_buffered_rollouts=2 \
    logger.tensorboard_enabled=true \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=false \
    logger.monitor_gpus=true \
    checkpointing.enabled=false \
    $@ \
    2>&1 | tee $RUN_LOG

# The rewards must come from the reward model, not a fallback to the math verifier.
if ! grep -q "REWARD MODEL ENVIRONMENT INITIALIZATION COMPLETE" $RUN_LOG; then
    echo "[ERROR] The reward-model environment never initialized; see $RUN_LOG."
    exit 1
fi

uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

uv run tests/check_metrics.py $JSON_METRICS \
    'len(data["train/token_mult_prob_error"]) == 2' \
    'max(data["train/token_mult_prob_error"]) < 1.05' \
    'len(data["train/reward"]) == 2' \
    'all_finite(data["train/reward"])'
