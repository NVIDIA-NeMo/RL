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
EXP_DIR=${EXP_DIR:-"$SCRIPT_DIR/automodel_sc_streaming_smoke"}
mkdir -p "$EXP_DIR"
EXP_DIR=$(realpath "$EXP_DIR")
RUN_DIR=$(mktemp -d "$EXP_DIR/run.XXXXXX")
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

# Cap each dispatch at one group so two ready groups still exercise streaming.
uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage" \
    --source="$PROJECT_ROOT/nemo_rl" examples/run_single_controller.py \
    --config "${SC_CONFIG:-examples/configs/grpo_math_1B_automodel_single_controller.yaml}" \
    grpo.max_num_steps=2 grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 grpo.seq_logprob_error_threshold=1000 \
    async_rl.min_groups_for_streaming_train=1 +async_rl.max_groups_for_streaming_train=1 \
    policy.train_micro_batch_size=1 policy.max_total_sequence_length=1024 \
    policy.sequence_packing.enabled=true policy.sequence_packing.train_mb_tokens=4096 \
    policy.sequence_packing.logprob_mb_tokens=4096 \
    policy.generation.max_new_tokens=512 policy.generation.vllm_cfg.enforce_eager=true \
    data.max_input_seq_length=512 logger.monitor_gpus=false \
    logger.log_dir="$RUN_DIR/logs" "$@" 2>&1 | tee "$RUN_DIR/train.log"

uv run tests/json_dump_tb_logs.py "$RUN_DIR/logs" \
    --output_path "$RUN_DIR/metrics.json" --error-on-conflicts --allow-conflicts-prefix rollout/
# Compare packed trainer logprobs with rollout logprobs kept in sample order.
uv run tests/check_metrics.py "$RUN_DIR/metrics.json" \
    'set(data["train/policy_train_dispatches"]) == {"1", "2"}' \
    'sorted(data["train/policy_train_dispatches"].values()) == [2, 2]' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'all_finite(data["train/gen_kl_error"])' \
    'max(data["train/gen_kl_error"]) < 0.002' \
    'max(data["train/num_masked_seqs_by_logprob_error"]) == 0'
echo "PASS: AutoModel SC streaming with sequence packing ($RUN_DIR)"
