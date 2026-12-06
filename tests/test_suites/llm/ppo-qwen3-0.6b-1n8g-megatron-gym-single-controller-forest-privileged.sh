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
export EXP_NAME="$(basename "$0" .sh)"
source "$SCRIPT_DIR/common.env"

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

# Run the existing checkpoint/resume suite with this recipe and output directory.
bash "$SCRIPT_DIR/ppo-qwen3-0.6b-1n8g-megatron-gym-single-controller-forest.sh" "$@"

cd "$PROJECT_ROOT"
for run in run1 run2; do
    uv run tests/check_metrics.py "$EXP_DIR/metrics_${run}.json" \
        'len(data["train/critic/privilege_prefix_tokens"]) == 2' \
        'min(data["train/critic/privilege_prefix_tokens"]) > 0'
done
