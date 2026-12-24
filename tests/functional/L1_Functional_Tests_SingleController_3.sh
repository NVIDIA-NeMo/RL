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

# Two-phase SimpleStorage capture on real Ray/ZMQ actors (CPU only).
run_test fast uv run --no-sync bash ./tests/functional/data_plane_simple_checkpoint_cpu.sh
# Native TQ + metadata-only completed replay recovery (#3480).
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_single_controller_tq_recovery.sh
# Same recovery flow with Mooncake CPU storage, forced onto its SSD offload;
# skips without an RDMA device.
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_mooncake_tq_recovery.sh
# Same flows with storage units: SimpleStorageUnits pinned by placement, and
# Mooncake CPU storage units as the only memory owners, with the default SSD
# offload settings and no spill expected (skips without RDMA).
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_single_controller_tq_recovery.sh simple_placed
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_mooncake_tq_recovery.sh mooncake_units
# Same recovery flow on the nixl data plane: default SSD tier with no spill,
# and forced onto the SSD tier (skip without an RDMA device).
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_nixl_tq_recovery.sh
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_nixl_tq_recovery.sh nixl_ssd
# Deterministic process restart with an admitted group held before canonical TQ
# commit, followed by exact-once redispatch at its stable group ID.
run_test fast uv run --no-sync bash ./tests/functional/grpo_dp_single_controller_unfinished_recovery.sh
# Compare two-source training before and after a checkpoint restart.
run_test fast uv run --no-sync bash ./tests/functional/grpo_multiple_dataloaders_single_controller.sh

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
