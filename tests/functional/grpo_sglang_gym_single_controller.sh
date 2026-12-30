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

# Two GPUs, one for Megatron training and one for SGLang generation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
out=$(mktemp -d "$PWD/tests/sglang_gym.XXXXXXXX")
gym=3rdparty/Gym-workspace/Gym
jq -c '.task_source = "mcqa_simple_agent"' "$gym/resources_servers/mcqa/data/example.jsonl" > "$out/train.jsonl"

uv run --no-sync coverage run -a --data-file="$PWD/tests/.coverage" --source="$PWD/nemo_rl" \
    examples/run_single_controller.py \
    --config examples/nemo_gym/grpo_qwen3_0_6b_sglang_single_controller.yaml \
    grpo.max_num_steps=2 data.train.data_path="$out/train.jsonl" data.validation=null \
    logger.log_dir="$out/logs" logger.tensorboard_enabled=true \
    logger.wandb_enabled=false logger.monitor_gpus=false 2>&1 | tee "$out/train.log"

uv run --no-sync python tests/json_dump_tb_logs.py "$out/logs" --output_path "$out/metrics.json"
uv run --no-sync python tests/check_metrics.py "$out/metrics.json" \
    'len(data["train/skipped_step"]) == 2' \
    'max(data["train/skipped_step"]) == 0' \
    'min(data["train/num_valid_samples"]) == 8' \
    'max(data["train/weight_version_lag_max"]) == 0' \
    'max(data["train/num_masked_seqs_by_logprob_error"]) == 0' \
    'max(data["train/token_mult_prob_error"]) < 1.05' \
    'median(data["train/gen_kl_error"]) < 1.3' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])'
