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
if [[ -z "${EXP_DIR:-}" ]]; then
    EXP_DIR=$SCRIPT_DIR/$(basename "$0" .sh)
    rm -rf "$EXP_DIR"
fi
export EXP_DIR
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

bash "$SCRIPT_DIR/automodel_sc_full_batch_smoke.sh" \
    policy.model_name=Qwen/Qwen2.5-Math-1.5B-Instruct \
    policy.dynamic_batching.enabled=true \
    policy.dynamic_batching.train_mb_tokens=1024 \
    policy.dynamic_batching.logprob_mb_tokens=2048 \
    grpo.num_prompts_per_step=3 grpo.num_generations_per_prompt=2 \
    policy.train_micro_batch_size=4 policy.logprob_batch_size=4 \
    "$@"

echo "PASS: AutoModel dynamic batching, generation, refit and checkpoint/resume ($EXP_DIR)"
