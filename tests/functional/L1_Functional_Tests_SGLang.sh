# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

run_test fast uv run --no-sync bash ./tests/functional/grpo_sglang_sync.sh
run_test fast uv run --no-sync bash ./tests/functional/grpo_sglang_async.sh
run_test env EXPECT=survival uv run --no-sync bash ./tests/functional/grpo_sglang_fault_tolerance_chaos.sh
run_test env EXPECT=bounded_failure uv run --no-sync bash ./tests/functional/grpo_sglang_fault_tolerance_chaos.sh
# Fault tolerance on, so the controller actor runs the monitor. It probes every 2 s from
# the start, as in the chaos tests: at the 60 s defaults a 2-step run may never probe.
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_single_controller_sglang.sh \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.use_fault_tolerance=true \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.rollout_health_check_interval=2 \
    policy.generation.sglang_cfg.sglang_fault_tolerance_config.rollout_health_check_first_wait=0
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_sglang_smoke.sh
# The SingleController chaos test needs 3 GPUs (1 trainer + 2 engines) and self-skips
# below that, so a pass on a 2-GPU runner says nothing about it.
_SGLANG_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l) || _SGLANG_GPUS=0
if (( _SGLANG_GPUS < 3 )); then
    echo "::warning title=SingleController SGLang chaos test skipped::It needs >= 3 GPUs; this runner has ${_SGLANG_GPUS}."
fi
run_test env EXPECT=survival uv run --no-sync bash ./tests/functional/grpo_sc_sglang_fault_tolerance_chaos.sh
run_test env EXPECT=bounded_failure uv run --no-sync bash ./tests/functional/grpo_sc_sglang_fault_tolerance_chaos.sh

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
