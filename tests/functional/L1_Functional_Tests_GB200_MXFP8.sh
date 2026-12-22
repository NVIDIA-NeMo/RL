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
set -xeuo pipefail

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

run_test fast uv run --extra vllm pytest -q --vllm-only \
    tests/unit/models/generation/test_mxfp8_prequant.py
run_test env REFIT_PREQUANTIZE=false uv run --no-sync bash \
    ./tests/functional/grpo_vllm_mxfp8_rollout_gb200.sh
run_test env REFIT_PREQUANTIZE=true uv run --no-sync bash \
    ./tests/functional/grpo_vllm_mxfp8_rollout_gb200.sh
# Native MXFP8 dense linear backends keep their runtime layouts across refit.
run_test env LINEAR_BACKEND=flashinfer_cutedsl uv run --no-sync bash \
    ./tests/functional/grpo_vllm_mxfp8_rollout_gb200.sh
run_test env REFIT_PREQUANTIZE=false LINEAR_BACKEND=flashinfer_trtllm uv run --no-sync bash \
    ./tests/functional/grpo_vllm_mxfp8_rollout_gb200.sh

# MXFP8 leg of the Megatron M-to-N reshard refit. Sized for 2 GPUs
# (cluster.gpus_per_node=2, 1 train + 1 gen), so it fits this shard's runner.
# MXFP8 inference is Blackwell-only, which is what this runner provides.
run_test env REFIT_PRECISION=mxfp8 uv run --no-sync bash ./tests/functional/grpo_megatron_generation_nccl_reshard_refit.sh

# Exercise FlashInfer on Blackwell for indexed and single-shard SGLang checkpoints.
run_test fast uv run --extra sglang pytest -q --sglang-only \
    tests/unit/models/generation/sglang/test_mxfp8_checkpoint_io.py
run_test fast uv run --no-sync bash ./tests/functional/grpo_sglang_mxfp8_rollout_gb200.sh

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
