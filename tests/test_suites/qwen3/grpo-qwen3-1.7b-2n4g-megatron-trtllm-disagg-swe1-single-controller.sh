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
NUM_NODES=2
GPUS_PER_NODE=4
STEPS_PER_RUN=5
MAX_STEPS=5
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))  # Round up
NUM_MINUTES=60
USES_SANDBOX=1
USE_GYM_CONTAINER=true
# ===== END CONFIG =====

exit_if_max_steps_reached

# On RoCE the TRT-LLM worker sets UCX_NET_DEVICES to the fabric rails itself; elsewhere
# this keeps NIXL KV transfer on the RDMA HCAs, not the image's management NIC.
export UCX_NET_DEVICES=all

# Run the experiment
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
    env.nemo_gym.uv_venv_dir=/opt/gym_venvs \
    $@ \
    2>&1 | tee $RUN_LOG

# A disagg replica serves through its frontends only. TrtllmGeneration's
# direct token-in-token-out path raises rather than silently running without
# disaggregation; surface that as an attributable failure instead of letting
# the run die with a bare traceback.
assert_not_grep \
    "PD disaggregation is only wired for the HTTP/NeMo-Gym rollout" \
    "$RUN_LOG" \
    "Rollouts took the direct engine path instead of the disagg frontends"

# Convert tensorboard logs to json
uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

# Only run metrics if the target step is reached
if [[ $(jq 'to_entries | .[] | select(.key == "train/loss") | .value | keys | map(tonumber) | max' $JSON_METRICS) -ge $MAX_STEPS ]]; then
    # Same gates as the vLLM sibling (grpo-qwen3-1.7b-1n8g-megatron-super-swe1).
    # token_mult_prob_error is the one that matters here: the KV handoff, the
    # base64 token-id relay and frontend-side tokenization all change how the
    # sampled tokens are produced, and any disagreement with the trainer's
    # recomputed logprobs shows up in it first.
    uv run tests/check_metrics.py $JSON_METRICS \
        'median(data["train/token_mult_prob_error"]) < 1.1' \
        "data['train/token_mult_prob_error']['$MAX_STEPS'] < 1.1" \
        'mean(data["train/gen_kl_error"]) < 0.02'

    # Clean up checkpoint directory after successful run to save space.
    rm -rf "$CKPT_DIR"
fi
