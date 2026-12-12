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

# Three-GPU end-to-end AutoModel full-batch SC smoke with CP=2 (2 train GPUs +
# 1 rollout GPU). Self-skips cleanly when fewer than 3 GPUs are visible (e.g.
# 2-GPU L1 runners).
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")

NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l) || NUM_GPUS=0
if (( NUM_GPUS < 3 )); then
    echo "SKIP: automodel_sc_cp_smoke requires >= 3 GPUs (2 train CP=2 + 1 rollout); found ${NUM_GPUS}"
    exit 0
fi

EXP_DIR=${EXP_DIR:-"$SCRIPT_DIR/automodel_sc_cp_smoke"}
mkdir -p "$EXP_DIR"
EXP_DIR=$(realpath "$EXP_DIR")
RUN_DIR=$(mktemp -d "$EXP_DIR/run.XXXXXX")
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage" \
    --source="$PROJECT_ROOT/nemo_rl" examples/run_grpo_single_controller.py \
    --config examples/configs/grpo_math_1B_automodel_single_controller.yaml \
    cluster.gpus_per_node=3 \
    policy.generation.colocated.resources.gpus_per_node=1 \
    policy.automodel_cfg.context_parallel_size=2 \
    grpo.max_num_steps=2 \
    grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 \
    grpo.seq_logprob_error_threshold=1000 \
    policy.train_micro_batch_size=1 \
    policy.max_total_sequence_length=1024 \
    policy.generation.max_new_tokens=512 \
    policy.generation.vllm_cfg.enforce_eager=true \
    data.max_input_seq_length=512 \
    logger.monitor_gpus=false \
    logger.log_dir="$RUN_DIR/logs" \
    "$@" 2>&1 | tee "$RUN_DIR/train.log"

uv run tests/json_dump_tb_logs.py "$RUN_DIR/logs" \
    --output_path "$RUN_DIR/metrics.json" \
    --error-on-conflicts --allow-conflicts-prefix rollout/
uv run tests/check_metrics.py "$RUN_DIR/metrics.json" \
    'set(data["train/loss"]) == {"1", "2"}' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'all_finite(data["train/gen_kl_error"])' \
    'all_finite(data["train/max_seq_mult_prob_error"])' \
    'max(data["train/weight_version_lag_max"]) == 0' \
    'max(data["train/num_masked_seqs_by_logprob_error"]) == 0' \
    'max(data["train/max_seq_mult_prob_error"]) < 1000' \
    'max(data["train/gen_kl_error"]) < 0.005' \
    'min(data["train/probs_ratio_clamped_min"]) > 0.79' \
    'max(data["train/probs_ratio_clamped_max"]) < 1.21'
echo "PASS: AutoModel full-batch SC CP=2 smoke ($RUN_DIR)"
