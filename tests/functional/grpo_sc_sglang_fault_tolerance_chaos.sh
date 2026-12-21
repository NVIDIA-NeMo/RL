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

# SingleController variant of grpo_sglang_fault_tolerance_chaos.sh: one Megatron
# trainer GPU and two TP=1 SGLang engines. The harness kills a busy engine; the
# controller actor's monitor reaps it, the other engine serves alone, and the next
# refit restarts the victim in the actor. Lookahead 1 keeps rollouts in flight across
# a refit, which the synchronous legacy test never does.
#
# EXPECT=survival requires the router to list the replacement at a new URL, the
# replacement to serve training with newer trainer weights, and every step to complete.
# EXPECT=bounded_failure allows no restart and requires the restart-budget error at the
# next refit.
#
# While it polls, the harness also fails if, before a replacement's refit, the router
# lists it at a URL neither engine had at the kill. The controller dispatches no new
# prompts during a refit, and retries reach only listed engines, so this run cannot
# time a retry against a pending replacement. Instead,
# test_fault_tolerance_real.py::test_replacements_are_unroutable_until_registered
# checks that replacements get fresh URLs, and that the router lists none of them
# and answers 503 until they are registered.
#
# Needs one node with >= 3 GPUs (1 trainer + 2 engines) and self-skips below that: the
# harness finds and kills engines by local PID, so they must run on the node that runs
# this script. NUM_GPUS overrides the local GPU count (for example with RAY_ADDRESS on a
# multi-node cluster); the engines must still land on this node.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath $SCRIPT_DIR/../..)
# Mark the current repo as safe, since wandb fetches metadata about the repo
git config --global --add safe.directory $PROJECT_ROOT

set -eou pipefail

EXPECT=${EXPECT:-survival}
case "$EXPECT" in
    survival) MAX_RESTARTS=1 ;;
    bounded_failure) MAX_RESTARTS=0 ;;
    *) echo "[chaos] EXPECT must be survival or bounded_failure; got '$EXPECT'"; exit 1 ;;
esac
MAX_STEPS=12

EXP_NAME=$(basename $0 .sh)-$EXPECT
EXP_DIR=$SCRIPT_DIR/$EXP_NAME
LOG_DIR=$EXP_DIR/logs
JSON_METRICS=$EXP_DIR/metrics.json
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

rm -rf $EXP_DIR $LOG_DIR
mkdir -p $EXP_DIR $LOG_DIR

if [[ -z ${NUM_GPUS:-} ]]; then
    if ! NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l); then
        echo "[chaos] Unable to query the GPU count. Set NUM_GPUS explicitly." >&2
        exit 1
    fi
fi
if (( NUM_GPUS < 3 )); then
    echo "[chaos] SKIP: needs >= 3 GPUs (1 trainer + 2 engines), found $NUM_GPUS."
    exit 0
fi

cd "$PROJECT_ROOT"
uv run --no-sync python tests/functional/_sglang_grpo_chaos.py \
    --expect "$EXPECT" --exp-dir "$EXP_DIR" --max-steps "$MAX_STEPS" \
    uv run --no-sync python "$PROJECT_ROOT/examples/run_single_controller.py" \
    --config "$PROJECT_ROOT/examples/configs/grpo_math_1B_sglang_single_controller.yaml" \
    policy.model_name=Qwen/Qwen3-0.6B \
    data.train.dataset_name=GSM8K \
    +data.train.subset=main \
    +data.train.split=train \
    +data.train.extract_answer=true \
    data.train.split_validation_size=0 \
    '~data.train.seed' \
    'policy.tokenizer.chat_template_kwargs={enable_thinking:false}' \
    grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 \
    grpo.seq_logprob_error_threshold=1000 \
    policy.train_global_batch_size=8 \
    policy.train_micro_batch_size=1 \
    cluster.num_nodes=1 \
    cluster.gpus_per_node=3 \
    policy.generation.colocated.resources.gpus_per_node=2 \
    policy.generation.sglang_cfg.sglang_server_config.num_gpus=2 \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.use_fault_tolerance=true \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.rollout_health_check_interval=2 \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.rollout_health_check_timeout=10 \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.rollout_health_check_first_wait=0 \
    "policy.generation.sglang_cfg.sglang_fault_tolerance_config.rollout_max_restart_attempts=$MAX_RESTARTS" \
    "grpo.max_num_steps=$MAX_STEPS" \
    logger.tensorboard_enabled=true \
    "logger.log_dir=$LOG_DIR" \
    logger.wandb_enabled=false \
    logger.monitor_gpus=false \
    checkpointing.enabled=false \
    data_plane.enabled=true \
    data_plane.impl=transfer_queue \
    data_plane.backend=simple \
    async_rl.sampler.name=in_order \
    async_rl.sampler.max_lookahead_versions=1 \
    async_rl.min_groups_for_streaming_train=2 \
    async_rl.max_inflight_prompts=2 \
    async_rl.max_buffered_rollouts=4 \
    "$@" \
    2>&1 | tee "$EXP_DIR/harness.log"

if [[ "$EXPECT" == survival ]]; then
    REPLACED_AT=$(jq .completed_step "$EXP_DIR/replacement.json")
    uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
    uv run tests/check_metrics.py "$JSON_METRICS" \
        'max(data["train/token_mult_prob_error"]) < 1.05' \
        "mean(data['train/grad_norm'], range_start=$((REPLACED_AT + 1))) > 0" \
        "mean(data['train/global_valid_toks'], range_start=$((REPLACED_AT + 1))) > 0"
fi
