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
# Shard: Nemotron Omni SingleController smokes with async vLLM generation and
# vLLM media token capture (images through Gym string_match, native video
# through Gym mcqa). Sibling of L1_Functional_Tests_GB200_Megatron_Omni_Single_Controller.

set -xeuo pipefail

SCRIPT_DIR=$(cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath "${SCRIPT_DIR}/../..")

cd "${PROJECT_ROOT}"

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

GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( GPU_COUNT < 2 )); then
    echo "SKIP: Nemotron Omni vLLM token-capture functional tests require at least two GB200 GPUs"
    exit 0
fi

# SingleController is non-colocated: one GPU trains the frozen-decoder policy
# and one GPU hosts async vLLM generation with the token-capture host.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# Packing the captured logprobs must not change what image capture stages.
run_test fast uv run --no-sync bash ./tests/functional/nemotron_omni_clevr_vllm_token_capture_single_controller_1n2g.sh ++policy.generation.vllm_cfg.flat_logprobs=true ++policy.generation.vllm_cfg.packed_capture_logprobs=true
run_test fast uv run --no-sync bash ./tests/functional/nemotron_omni_gym_video_vllm_token_capture_single_controller_1n2g.sh
# Kills and restores a run mid-decode on image prompts; full mode only.
run_test uv run --no-sync bash ./tests/functional/nemotron_omni_clevr_vllm_prefix_recovery_single_controller_1n2g.sh

cd "${PROJECT_ROOT}/tests"
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
