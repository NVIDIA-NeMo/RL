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

#!/bin/bash
set -xeuo pipefail # Exit immediately if a command exits with a non-zero status

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_ROOT=$(realpath ${SCRIPT_DIR}/../..)

cd ${PROJECT_ROOT}

# run_test [fast] <command...>
# - "run_test fast <cmd>" = always runs (both fast and full modes)
# - "run_test <cmd>"      = only runs in full mode; skipped when FAST=1
run_test() {
    if [[ "$1" == "fast" ]]; then
        shift
        time "$@"
    elif [[ "${FAST:-0}" == "1" ]]; then
        echo "FAST: Skipping: $*"
    else
        time "$@"
    fi
}

run_test fast env SC_VALIDATION_SMOKE=1 uv run --no-sync bash ./tests/functional/grpo_dp_single_controller.sh \
    grpo.max_num_steps=3 grpo.val_at_start=true grpo.val_period=2 grpo.val_at_end=true \
    grpo.max_val_samples=2 grpo.val_batch_size=2 grpo.val_num_generations_per_prompt=2 \
    policy.generation.val_temperature=0.5 checkpointing.enabled=true \
    checkpointing.keep_top_k=null checkpointing.metric_name=val:pass_k checkpointing.save_optimizer=false
# Same non-colocated vLLM SingleController smoke, but install refitted weights
# through vLLM's native reload_weights API.
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_single_controller_reload_refit.sh
run_test fast uv run --no-sync bash ./tests/functional/ppo_async_single_controller.sh
run_test fast uv run --no-sync bash ./tests/functional/ppo_async_single_controller_streaming.sh
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller.sh \
    ++async_rl.trainer_warmup.enabled=true
# Same SC + Gym recipe with the trainer replaced by the cpu stand-in: the only
# end-to-end check of run_single_controller_simulator.py in rollout_only mode.
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_rollout_only.sh

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
