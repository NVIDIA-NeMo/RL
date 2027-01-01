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

: "${OSWORLD_EVAL_MODE:?OSWORLD_EVAL_MODE must be sft or checkpoint}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/runtime_env.sh"
"$SCRIPT_DIR/prepare_gym_agent.sh"
cd "$OSWORLD_RL_ROOT"

exec "$OSWORLD_DRIVER_PYTHON" \
  examples/nemo_gym/run_grpo_nemo_gym.py \
  --config "$CONFIG" \
  "${OVERRIDES[@]}"
