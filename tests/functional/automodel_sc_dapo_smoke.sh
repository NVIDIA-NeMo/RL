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

CONFIG=examples/configs/recipes/qwen/qwen2.5/dapo-qwen2.5-1.5b-instruct-1n8g-automodel-single-controller.yaml
uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage" \
    --source="$PROJECT_ROOT/nemo_rl" examples/run_single_controller.py \
    --config "$CONFIG" \
    cluster.gpus_per_node=2 policy.generation.colocated.resources.gpus_per_node=1 \
    policy.max_total_sequence_length=1024 policy.generation.max_new_tokens=512 \
    policy.generation.vllm_cfg.enforce_eager=true data.max_input_seq_length=512 \
    grpo.reward_shaping.max_response_length=512 \
    grpo.reward_shaping.overlong_buffer_length=128 \
    grpo.max_num_steps=4 grpo.num_prompts_per_step=10 grpo.num_generations_per_prompt=4 \
    grpo.dynamic_sampling_max_gen_batches=10 \
    async_rl.sampler.max_lookahead_versions=0 \
    async_rl.min_groups_for_streaming_train=4 +async_rl.max_groups_for_streaming_train=4 \
    loss_fn.use_importance_sampling_correction=true \
    checkpointing.enabled=false logger.monitor_gpus=false \
    logger.log_dir="$RUN_DIR/logs" "$@" 2>&1 | tee "$RUN_DIR/train.log"

uv run tests/json_dump_tb_logs.py "$RUN_DIR/logs" \
    --output_path "$RUN_DIR/metrics.json" \
    --error-on-conflicts --allow-conflicts-prefix rollout/
uv run tests/check_metrics.py "$RUN_DIR/metrics.json" \
    'set(data["train/loss"]) == {"1", "2", "3", "4"}' \
    'set(data["train/policy_train_dispatches"]) == {"1", "2", "3", "4"}' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'max(data["train/zero_variance_prompt_groups"]) > 0' \
    'max(data["train/replaced_prompt_groups"]) > 0' \
    'min(data["train/policy_train_dispatches"]) > 1' \
    'max(data["train/skipped_step"]) == 0'
echo "PASS: AutoModel SC DAPO filtering, replacement and streamed training ($RUN_DIR)"
