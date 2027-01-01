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

# Two-GPU end-to-end SC smoke and checkpoint/resume mechanics, matching the
# MCore SC functional layer. Set SC_SAMPLER=weight_fifo to exercise one
# lookahead batch across a refit and restart. This checks progress and batch
# composition without requiring identical generations across launches.
set -euo pipefail
sampler=${SC_SAMPLER:-in_order}
case "$sampler" in
    in_order|weight_fifo) ;;
    *) echo "FAIL: SC_SAMPLER must be in_order or weight_fifo"; exit 1 ;;
esac
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
CONFIG=examples/configs/grpo_math_1B_automodel_single_controller.yaml
LORA=false
if [[ ${1:-} == --lora ]]; then
    shift
    LORA=true
    CONFIG=examples/configs/grpo_math_1B_automodel_lora_single_controller.yaml
fi
# A fresh directory prevents stale checkpoints/metrics from satisfying assertions.
if [[ -z "${EXP_DIR:-}" ]]; then
    EXP_DIR=$SCRIPT_DIR/$(basename "$0" .sh)
    if $LORA; then EXP_DIR+=_lora; fi
    rm -rf "$EXP_DIR"
fi
mkdir -p "$EXP_DIR"
EXP_DIR=$(realpath "$EXP_DIR")
CKPT_DIR=$EXP_DIR/ckpts
if [[ -e "$CKPT_DIR" ]]; then
    echo "FAIL: use a fresh EXP_DIR; checkpoint directory already exists: $CKPT_DIR"
    exit 1
fi
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

TRAIN_CMD=(
    uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage"
    --source="$PROJECT_ROOT/nemo_rl" examples/run_single_controller.py
    --config "$CONFIG"
    grpo.max_num_steps=4
    grpo.num_prompts_per_step=2
    grpo.num_generations_per_prompt=4
    grpo.seq_logprob_error_threshold=1000
    policy.train_micro_batch_size=1
    policy.max_total_sequence_length=1024
    policy.generation.max_new_tokens=512
    policy.generation.vllm_cfg.enforce_eager=true
    data.max_input_seq_length=512
    checkpointing.enabled=true
    logger.monitor_gpus=false
    checkpointing.checkpoint_dir="$CKPT_DIR"
    checkpointing.save_period=2
)
if [[ "$sampler" == weight_fifo ]]; then
    TRAIN_CMD+=(
        async_rl.sampler.name=weight_fifo +async_rl.sampler.max_staleness_versions=1
        async_rl.max_inflight_prompts=4 async_rl.max_buffered_rollouts=4
        loss_fn.use_importance_sampling_correction=true
    )
fi

# Keep max_num_steps identical across both launches. The timeout saves at the
# first step boundary, then the second launch restores and advances to step 4.
"${TRAIN_CMD[@]}" "$@" checkpointing.checkpoint_must_save_by=00:00:00:01 \
    logger.log_dir="$EXP_DIR/logs/run1" 2>&1 | tee "$EXP_DIR/run1.log"
grep -q "Timeout has been reached, stopping training early" "$EXP_DIR/run1.log"

check_checkpoint() {
    local step=$1
    local artifact
    for artifact in training_info.json config.yaml policy/weights policy/optimizer \
        train_dataloader.pt replay_buffer_metadata.pt data_plane; do
        test -e "$CKPT_DIR/step_$step/$artifact" || {
            echo "FAIL: missing step_$step/$artifact"; return 1;
        }
    done
    if $LORA; then
        local adapter="$CKPT_DIR/step_$step/policy/weights/model"
        test -s "$adapter/adapter_model.safetensors"
        test -s "$adapter/adapter_config.json"
    fi
    grep -q "\"current_step\": $step" "$CKPT_DIR/step_$step/training_info.json"
    grep -q "\"sampler_name\": \"$sampler\"" "$CKPT_DIR/step_$step/training_info.json"
    test ! -e "$CKPT_DIR/step_$step/replay_buffer.pt"
    if compgen -G "$CKPT_DIR/tmp_step_*" > /dev/null; then
        echo "FAIL: checkpoint finalization left tmp_step_*"; return 1
    fi
}
check_checkpoint 1

"${TRAIN_CMD[@]}" "$@" checkpointing.checkpoint_must_save_by=null \
    logger.log_dir="$EXP_DIR/logs/run2" 2>&1 | tee "$EXP_DIR/run2.log"
grep -q "Restoring dataloader state from checkpoint" "$EXP_DIR/run2.log"
grep -q "Restoring replay buffer metadata" "$EXP_DIR/run2.log"
grep -qF "replay group(s) from checkpoint" "$EXP_DIR/run2.log"
check_checkpoint 4

# The stall watchdog logs rollout/* counters every tick under the current train
# step, so a slow checkpoint save yields two values for one step. Those keep the
# latest value; any other metric logged twice for one step is still an error.
for run in 1 2; do
    expected_steps='{"1"}'
    if [[ $run == 2 ]]; then expected_steps='{"2", "3", "4"}'; fi
    checks=('max(data["train/weight_version_lag_max"]) == 0')
    if [[ "$sampler" == weight_fifo && $run == 2 ]]; then
        checks=(
            'min(data["train/weight_version_lag_max"]) >= 0'
            'max(data["train/weight_version_lag_max"]) == 1'
            'sorted(data["train/policy_train_dispatches"].values()) == [1, 1, 1]'
            'sorted(data["staleness/total/num_groups"].values()) == [2, 2, 2]'
            'sorted(data["staleness/total/variance"].values()) == [0, 0, 0]'
            'min(data["timing/train/weight_sync"]) > 0'
        )
    fi
    uv run tests/json_dump_tb_logs.py "$EXP_DIR/logs/run$run" \
        --output_path "$EXP_DIR/metrics$run.json" \
        --error-on-conflicts --allow-conflicts-prefix rollout/
    uv run tests/check_metrics.py "$EXP_DIR/metrics$run.json" \
        "set(data[\"train/loss\"]) == $expected_steps" \
        'all_finite(data["train/loss"])' \
        'all_finite(data["train/grad_norm"])' \
        'all_finite(data["train/gen_kl_error"])' \
        'all_finite(data["train/max_seq_mult_prob_error"])' \
        "${checks[@]}" \
        'max(data["train/num_masked_seqs_by_logprob_error"]) == 0' \
        'max(data["train/max_seq_mult_prob_error"]) < 1000' \
        'max(data["train/gen_kl_error"]) < 0.002' \
        'min(data["train/probs_ratio_clamped_min"]) > 0.79' \
        'max(data["train/probs_ratio_clamped_max"]) < 1.21'
done
echo "PASS: AutoModel full-batch SC $sampler training and checkpoint/resume ($EXP_DIR)"

if $LORA; then
    # Exercise a nonzero first refit with a fresh optimizer and KL reference.
    EXP_DIR="$EXP_DIR/streaming" SC_CONFIG="$CONFIG" \
        bash "$SCRIPT_DIR/automodel_sc_streaming_smoke.sh" "$@" \
        async_rl.sampler.max_lookahead_versions=1 \
        async_rl.max_inflight_prompts=4 async_rl.max_buffered_rollouts=4 \
        policy.automodel_cfg.lora_cfg.restore_from="$CKPT_DIR/step_4/policy/weights"
fi
