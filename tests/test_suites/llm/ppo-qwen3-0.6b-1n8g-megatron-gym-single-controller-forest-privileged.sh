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
# Test privileged critic prefixes on multi-step tool rollouts before and after resume.
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source $SCRIPT_DIR/common.env

# ===== BEGIN CONFIG =====
NUM_NODES=1
GPUS_PER_NODE=8
STEPS_PER_RUN=4
MAX_STEPS=4
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))  # Round up
# Both training runs (2 steps, then resume to 4) happen inside one job; each
# pays model load plus nemo_gym server startup.
NUM_MINUTES=60
# ===== END CONFIG =====

exit_if_max_steps_reached

cd $PROJECT_ROOT

# Use the pinned Gym examples for a small, deterministic functional fixture.
DATA_DIR="$EXP_DIR/data"
mkdir -p "$DATA_DIR"
SOURCE=3rdparty/Gym-workspace/Gym/resources_servers/example_multi_step/data/example.jsonl
for split in train validation; do
    jq -cs --arg split "$split" '
        (if $split == "train" then .[:-1] else .[-1:] end)[] |
        if (.expected_synonym_values | type == "array" and length > 0) then
            .ground_truth = .expected_synonym_values |
            .agent_ref = {type: "responses_api_agents", name: "browsecomp_agent"}
        else error("missing expected synonym values") end
    ' "$SOURCE" > "$DATA_DIR/$split.jsonl"
    test -s "$DATA_DIR/$split.jsonl"
done
TRAIN_PATH="$DATA_DIR/train.jsonl"
VALIDATION_PATH="$DATA_DIR/validation.jsonl"

# Both runs start from this job's own checkpoints.
rm -rf $CKPT_DIR

for run_spec in "run1 2" "run2 4"; do
    read -r run steps <<< "$run_spec"
    uv run examples/run_grpo_single_controller.py \
        --config $CONFIG_PATH \
        ppo.max_num_steps=$steps \
        logger.log_dir=$LOG_DIR/$run \
        logger.wandb_enabled=True \
        logger.wandb.project=nemo-rl \
        logger.wandb.name=${EXP_NAME}_${run} \
        logger.monitor_gpus=True \
        logger.tensorboard_enabled=True \
        checkpointing.enabled=True \
        checkpointing.checkpoint_dir=$CKPT_DIR \
        checkpointing.metric_name=null \
        checkpointing.save_period=1 \
        ++checkpointing.save_data_plane=true \
        data.train.data_path=$TRAIN_PATH \
        data.validation.data_path=$VALIDATION_PATH \
        "$@" \
        2>&1 | tee $EXP_DIR/${run}.log
    if [[ $run == run1 ]]; then
        test -d $CKPT_DIR/step_2/value/weights
        test -d $CKPT_DIR/step_2/data_plane
        test -f $CKPT_DIR/step_2/replay_buffer_metadata.pt
    fi
    expected_policy_steps=2
    if [[ $run == run1 ]]; then expected_policy_steps=1; fi
    metrics=$EXP_DIR/metrics_${run}.json
    uv run tests/json_dump_tb_logs.py $LOG_DIR/$run --output_path $metrics
    uv run tests/check_metrics.py $metrics \
        'len(data["train/critic/privilege_prefix_tokens"]) == 2' \
        'min(data["train/critic/privilege_prefix_tokens"]) > 0' \
        'max(data["train/finalize/total_ms"]) > 0' \
        'len(data["train/critic/loss"]) == 2' \
        "len(data[\"train/loss\"]) == ${expected_policy_steps}" \
        'max(data["train/critic/loss"]) < 1.5' \
        'min(data["train/critic/loss"]) >= 0' \
        'max(data["train/token_mult_prob_error"]) < 1.05' \
        'max(data["train/empty_final_answer_rate"]) <= 1' \
        'max(data["train/unwanted_token_rate"]) <= 1'
    if [[ $run == run1 ]]; then
        uv run tests/check_metrics.py "$metrics" 'max(data["train/global_valid_seqs"]) > 8'
    fi
done


grep -q "Restoring replay buffer metadata" $EXP_DIR/run2.log
test -d $CKPT_DIR/step_4/policy/weights
test -d $CKPT_DIR/step_4/value/weights

# The resumed run's metrics end at MAX_STEPS, so a rerun of this job is skipped.
cp $EXP_DIR/metrics_run2.json $JSON_METRICS

# Clean up checkpoint directory after successful run to save space.
rm -rf "$CKPT_DIR"
