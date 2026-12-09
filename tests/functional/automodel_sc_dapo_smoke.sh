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

set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
EXP_DIR=${EXP_DIR:-"$SCRIPT_DIR/automodel_sc_dapo_smoke"}
mkdir -p "$EXP_DIR"
RUN_DIR=$(mktemp -d "$EXP_DIR/run.XXXXXX")
RUN_DIR=$(realpath "$RUN_DIR")
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

CONFIG=examples/configs/recipes/llm/dapo-qwen2.5-1.5b-instruct-1n8g-automodel-single-controller.yaml
COMMON=(
    --config "$CONFIG"
    cluster.gpus_per_node=4 policy.generation.colocated.resources.gpus_per_node=2
    policy.max_total_sequence_length=1024 policy.generation.max_new_tokens=512
    policy.generation.vllm_cfg.enforce_eager=true data.max_input_seq_length=512
    grpo.reward_shaping.max_response_length=512
    grpo.reward_shaping.overlong_buffer_length=128
    logger.monitor_gpus=false
)
for mode in full_batch streaming; do
    chunk_groups=10
    if [[ $mode == streaming ]]; then chunk_groups=4; fi
    mkdir -p "$RUN_DIR/$mode"
    for scenario in full tail below_floor empty budget budget_after_dispatch; do
        if [[ $scenario == budget_after_dispatch && $mode != streaming ]]; then continue; fi
        export DAPO_TEST_SCENARIO=$scenario
        export DAPO_TEST_EVENTS="$RUN_DIR/$mode/$scenario.jsonl"
        budget=3
        if [[ $scenario == budget* ]]; then budget=2; fi
        set +e
        uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage" \
            --source="$PROJECT_ROOT/nemo_rl" tests/functional/_single_controller_dapo_hook.py \
            "${COMMON[@]}" "$@" \
            grpo.max_num_steps=1 grpo.max_num_epochs=1 grpo.num_prompts_per_step=10 \
            grpo.num_generations_per_prompt=4 grpo.dynamic_sampling_max_gen_batches="$budget" \
            data.shuffle=false checkpointing.enabled=false \
            loss_fn.force_on_policy_ratio=true loss_fn.use_importance_sampling_correction=false \
            grpo.seq_logprob_error_threshold=null \
            async_rl.sampler.max_lookahead_versions=0 \
            async_rl.min_groups_for_streaming_train="$chunk_groups" \
            +async_rl.max_groups_for_streaming_train="$chunk_groups" \
            logger.log_dir="$RUN_DIR/$mode/$scenario" 2>&1 | tee "$RUN_DIR/$mode/$scenario.log"
        status=${PIPESTATUS[0]}
        set -e
        if [[ $scenario == budget* ]]; then
            test "$status" -ne 0
            grep -q 'past the grpo.dynamic_sampling_max_gen_batches=2' "$RUN_DIR/$mode/$scenario.log"
            uv run tests/functional/_single_controller_dapo_hook.py --check
        else
            test "$status" -eq 0
            uv run tests/json_dump_tb_logs.py "$RUN_DIR/$mode/$scenario" \
                --output_path "$RUN_DIR/$mode/$scenario-metrics.json" \
                --error-on-conflicts --allow-conflicts-prefix rollout/
            if [[ $scenario == full || $scenario == tail ]]; then
                uv run tests/check_metrics.py "$RUN_DIR/$mode/$scenario-metrics.json" \
                    'all_finite(data["train/loss"])' 'all_finite(data["train/grad_norm"])' \
                    'max(data["train/zero_variance_prompt_groups"]) >= 5' \
                    'max(data["train/replaced_prompt_groups"]) > 0' \
                    'max(data["train/skipped_step"]) == 0'
            else
                uv run tests/check_metrics.py "$RUN_DIR/$mode/$scenario-metrics.json" \
                    'min(data["train/skipped_step"]) == 1'
            fi
        fi
    done
done

for lookahead in 0 1; do
    live_dir="$RUN_DIR/live-$lookahead"
    checkpoint_dir="$live_dir/ckpts"
    train_cmd=(
        uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage"
        --source="$PROJECT_ROOT/nemo_rl" examples/run_grpo_single_controller.py "${COMMON[@]}"
        grpo.max_num_steps=4 grpo.num_prompts_per_step=10 grpo.num_generations_per_prompt=4
        grpo.dynamic_sampling_max_gen_batches=10
        checkpointing.enabled=true checkpointing.save_period=2
        checkpointing.checkpoint_dir="$checkpoint_dir"
        async_rl.sampler.max_lookahead_versions="$lookahead"
        async_rl.min_groups_for_streaming_train=4 +async_rl.max_groups_for_streaming_train=4
        async_rl.max_inflight_prompts="$(( (lookahead + 1) * 10 ))"
        async_rl.max_buffered_rollouts="$(( (lookahead + 1) * 10 ))"
        loss_fn.use_importance_sampling_correction=true
    )
    mkdir -p "$live_dir"
    "${train_cmd[@]}" "$@" checkpointing.checkpoint_must_save_by=00:00:00:01 \
        logger.log_dir="$live_dir/run1" 2>&1 | tee "$live_dir/run1.log"
    grep -q 'Timeout has been reached, stopping training early' "$live_dir/run1.log"
    "${train_cmd[@]}" "$@" checkpointing.checkpoint_must_save_by=null \
        logger.log_dir="$live_dir/run2" 2>&1 | tee "$live_dir/run2.log"
    grep -q 'Restoring dataloader state from checkpoint' "$live_dir/run2.log"
    grep -q 'Restoring replay buffer metadata' "$live_dir/run2.log"
    for step in 1 4; do
        for artifact in training_info.json policy/weights policy/optimizer \
            train_dataloader.pt replay_buffer_metadata.pt data_plane; do
            test -e "$checkpoint_dir/step_$step/$artifact"
        done
    done
    for run in 1 2; do
        expected_steps='{"1"}'
        if [[ $run == 2 ]]; then expected_steps='{"2", "3", "4"}'; fi
        uv run tests/json_dump_tb_logs.py "$live_dir/run$run" \
            --output_path "$live_dir/metrics$run.json" \
            --error-on-conflicts --allow-conflicts-prefix rollout/
        uv run tests/check_metrics.py "$live_dir/metrics$run.json" \
            "set(data[\"train/loss\"]) == $expected_steps" \
            'all_finite(data["train/loss"])' 'all_finite(data["train/grad_norm"])' \
            'all_finite(data["train/gen_kl_error"])' \
            'max(data["train/zero_variance_prompt_groups"]) > 0' \
            'max(data["train/replaced_prompt_groups"]) > 0' \
            'min(data["train/policy_train_dispatches"]) > 1' \
            "max(data[\"train/weight_version_lag_max\"]) <= $lookahead" \
            'max(data["train/skipped_step"]) == 0'
    done
done
echo "PASS: AutoModel DAPO full/streaming filtering, tails, generation and resume ($RUN_DIR)"
