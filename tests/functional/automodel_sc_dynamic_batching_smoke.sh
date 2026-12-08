#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
export EXP_DIR=${EXP_DIR:-$(mktemp -d "$SCRIPT_DIR/automodel-sc-dynamic.XXXXXX")}
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

bash "$SCRIPT_DIR/automodel_sc_full_batch_smoke.sh" \
    --config examples/configs/recipes/llm/grpo-qwen2.5-math-1.5b-instruct-1n4g-automodel-single-controller-dynamicbatch.yaml \
    grpo.num_prompts_per_step=3 grpo.num_generations_per_prompt=2 \
    policy.train_micro_batch_size=2 policy.logprob_batch_size=2 \
    "$@"

uv run tests/check_metrics.py "$EXP_DIR/metrics2.json" \
    'max(data["train/dynamic_batching/shapes_per_rank"]) >= 2' \
    'min(data["train/dynamic_batching/microbatches"]) > 0' \
    'min(data["train/dynamic_batching/padded_tokens"]) > 0'
echo "PASS: AutoModel dynamic shapes, generation, refit and checkpoint/resume ($EXP_DIR)"
