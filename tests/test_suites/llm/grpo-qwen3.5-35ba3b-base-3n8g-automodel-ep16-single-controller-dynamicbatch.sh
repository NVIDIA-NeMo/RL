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
source "$SCRIPT_DIR/common.env"
# ===== BEGIN CONFIG =====
NUM_NODES=3
STEPS_PER_RUN=4
MAX_STEPS=4
NUM_RUNS=1
NUM_MINUTES=100
# ===== END CONFIG =====

mkdir -p "$EXP_DIR"
export EXP_DIR=$(mktemp -d "$EXP_DIR/dynamic.XXXXXX")
bash "$PROJECT_ROOT/tests/functional/automodel_sc_dynamic_batching_smoke.sh" \
    --config "$CONFIG_PATH" grpo.num_prompts_per_step=8 \
    grpo.num_generations_per_prompt=4 policy.train_micro_batch_size=1 \
    policy.logprob_batch_size=1 policy.max_total_sequence_length=4096 \
    policy.generation.max_new_tokens=2048 data.max_input_seq_length=2048 "$@"
rm -rf "$EXP_DIR/ckpts"
