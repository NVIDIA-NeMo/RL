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

# Score centering through capture, canonical TQ columns, trainer gather and loss.
run_test fast uv run --no-sync bash ./tests/functional/grpo_score_centering_gym_single_controller.sh
run_test fast uv run --no-sync bash ./tests/functional/grpo_score_centering_filtered_gym_single_controller.sh
# BrowseComp compaction smoke (valid rows must prove a context boundary), then
# resumed from step 10 to 12.
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_context_compaction_resume.sh
# Exercise the trainer's group-weight column before and after restore, too.
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_context_compaction_resume.sh loss_fn.normalization=group_token_mean
# Periodic native-TQ snapshot while a streamed step owns only part of its
# rollout batch, followed by SIGKILL and rollback to the durable trainer anchor.
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_streaming_recovery.sh
# Native (non-Gym) rollouts rewarded by a reward-model env on its own GPU.
run_test fast uv run --no-sync bash ./tests/functional/grpo_rm_env_single_controller.sh

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
