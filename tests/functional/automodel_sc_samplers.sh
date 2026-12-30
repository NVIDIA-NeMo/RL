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

# One training GPU and one async vLLM GPU. Leave room for a second prompt batch
# so the trainer can consume rollouts started before the previous refit.
set -euo pipefail
case "${1:-}" in
    ready_first|weight_fifo|windowed)
        samplers=("$1")
        shift
        ;;
    ""|*=*|-*)
        samplers=(ready_first weight_fifo windowed)
        ;;
    *)
        echo "Usage: $0 [ready_first|weight_fifo|windowed] [overrides...]" >&2
        exit 2
        ;;
esac

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
EXP_DIR=${EXP_DIR:-"$SCRIPT_DIR/automodel_sc_samplers"}
mkdir -p "$EXP_DIR"
EXP_DIR=$(realpath "$EXP_DIR")
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

for sampler in "${samplers[@]}"; do
    run_dir=$(mktemp -d "$EXP_DIR/$sampler.XXXXXX")
    uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage" \
        --source="$PROJECT_ROOT/nemo_rl" examples/run_single_controller.py \
        --config examples/configs/grpo_math_1B_automodel_single_controller.yaml \
        grpo.max_num_steps=4 grpo.num_prompts_per_step=2 \
        grpo.num_generations_per_prompt=4 grpo.seq_logprob_error_threshold=1000 \
        async_rl.sampler.name="$sampler" +async_rl.sampler.max_staleness_versions=1 \
        async_rl.max_inflight_prompts=4 async_rl.max_buffered_rollouts=4 \
        loss_fn.use_importance_sampling_correction=true \
        policy.train_micro_batch_size=1 policy.max_total_sequence_length=1024 \
        policy.generation.max_new_tokens=512 policy.generation.vllm_cfg.enforce_eager=true \
        data.max_input_seq_length=512 logger.monitor_gpus=false \
        logger.log_dir="$run_dir/logs" "$@" 2>&1 | tee "$run_dir/train.log"

    # ready_first bounds admission only. Already admitted stragglers can be older.
    checks=()
    if [[ "$sampler" == ready_first ]]; then
        checks+=('max(data["train/weight_version_lag_max"]) >= 1')
        checks+=('max(data["train/evicted_stale_prompt_groups"]) == 0')
    else
        checks+=('max(data["train/weight_version_lag_max"]) == 1')
    fi
    if [[ "$sampler" == weight_fifo ]]; then
        checks+=('max(data["staleness/total/variance"]) == 0')
    fi
    uv run tests/json_dump_tb_logs.py "$run_dir/logs" \
        --output_path "$run_dir/metrics.json" --error-on-conflicts --allow-conflicts-prefix rollout/
    uv run tests/check_metrics.py "$run_dir/metrics.json" \
        'set(data["train/loss"]) == {"1", "2", "3", "4"}' \
        'all_finite(data["train/loss"])' \
        'all_finite(data["train/grad_norm"])' \
        'all_finite(data["train/gen_kl_error"])' \
        'median(data["train/token_mult_prob_error"]) < 1.1' \
        'max(data["train/num_masked_seqs_by_logprob_error"]) == 0' \
        'sorted(data["train/policy_train_dispatches"].values()) == [1, 1, 1, 1]' \
        'sorted(data["staleness/total/num_groups"].values()) == [2, 2, 2, 2]' \
        'min(data["train/weight_version_lag_max"]) >= 0' \
        "${checks[@]}"
    echo "PASS: AutoModel full-batch SC $sampler ($run_dir)"
done
