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

# Rollout-only simulator e2e with SGLang generation on the native math env:
# examples/run_single_controller_simulator.py on
# examples/configs/grpo_math_1B_sglang_single_controller.yaml with the trainer stubbed
# out (no_op train backend) and a no-op refit. With SGLang the pause lives inside the
# synchronizer, so each simulated refit still pauses the engine, flushes its KV cache
# and holds for refit_time_s before resuming; the gate on timing/train/weight_sync
# checks that hold happened. Uses the same math data as grpo_dp_single_controller_sglang.sh.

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
# The 512-token context must fit a final answer for the math verifier.
uv run --group test coverage run -a --data-file=$PROJECT_ROOT/tests/.coverage --source=$PROJECT_ROOT/nemo_rl \
    $PROJECT_ROOT/examples/run_single_controller_simulator.py \
    --config $PROJECT_ROOT/examples/configs/grpo_math_1B_sglang_single_controller.yaml \
    --simulator-config $PROJECT_ROOT/examples/configs/simulator/rollout_only.yaml \
    simulator.num_steps=4 \
    simulator.train_time_s=10 \
    simulator.refit_time_s=3 \
    policy.model_name=Qwen/Qwen3-0.6B \
    'policy.tokenizer.chat_template_kwargs={enable_thinking:false}' \
    grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 \
    grpo.seq_logprob_error_threshold=1000 \
    policy.train_global_batch_size=8 \
    policy.train_micro_batch_size=1 \
    cluster.gpus_per_node=2 \
    logger.tensorboard_enabled=true \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=false \
    logger.monitor_gpus=false \
    checkpointing.enabled=false \
    data_plane.enabled=true \
    data_plane.impl=transfer_queue \
    data_plane.backend=simple \
    async_rl.sampler.name=in_order \
    async_rl.sampler.max_lookahead_versions=0 \
    async_rl.min_groups_for_streaming_train=2 \
    async_rl.max_inflight_prompts=2 \
    async_rl.max_buffered_rollouts=2 \
    $@ \
    2>&1 | tee $RUN_LOG

# Gate the SGLang stand-in by name: the hold-time gate below passes for any no-op synchronizer.
grep -q "weight_sync=SGLangNoOpWeightSynchronizer" $RUN_LOG

if [[ "${RUN_CONVERGENCE_CHECKS:-1}" == "1" ]]; then
    uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

    # Liveness: the math env scored a rollout and all four steps ran. Fidelity: no
    # trainer-side stage runs, so the training/generation ratio is absent.
    # Refit: the SGLang no-op synchronizer pauses, flushes and holds refit_time_s every step.
    uv run tests/check_metrics.py $JSON_METRICS \
        'max(data["train/unfiltered_reward"]) > 0' \
        '"train/max_seq_mult_prob_error" not in data' \
        'min(data["timing/train/weight_sync"]) >= 3' \
        'min(data["train/simulated_train_time_s"]) >= 0' \
        'max(data["train/simulated_train_idle_skipped_s"]) <= 10' \
        'len(data["train/simulated_train_time_s"]) == 4'
fi
