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

run_test      uv run --no-sync bash ./tests/functional/dpo_automodel_lora.sh

# Exercise refit after a training step with TE attention and no state-dict adapter.
run_test      uv run --no-sync bash ./tests/functional/grpo.sh \
    ++policy.automodel_cfg.automodel_kwargs.force_hf=false \
    ++policy.automodel_cfg.automodel_kwargs.backend._target_=nemo_automodel.components.models.common.utils.BackendConfig \
    ++policy.automodel_cfg.automodel_kwargs.backend.attn=te
run_test      uv run tests/check_metrics.py tests/functional/grpo/metrics.json \
    'data["timing/train/prepare_for_generation/transfer_and_update_weights"]["2"] > 0'

run_test      uv run --no-sync bash ./tests/functional/grpo_automodel_lora.sh
run_test      uv run --no-sync bash ./tests/functional/grpo_automodel_ref_anchor_resume.sh
run_test      uv run --no-sync bash ./tests/functional/grpo_automodel_lora_async.sh
run_test      uv run --no-sync bash ./tests/functional/grpo_automodel_lora_non_colocated.sh
run_test      uv run --no-sync bash ./tests/functional/sft_automodel_lora.sh
run_test      uv run --no-sync bash ./tests/functional/test_automodel_extra_installed_correctly.sh
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_full_batch_smoke.sh
# Exercise native sampler staging and replay with vLLM's packed output.
run_test fast env EXP_NAME=automodel_sc_sampler uv run --no-sync bash ./tests/functional/grpo_dp_single_controller.sh \
    --config examples/configs/grpo_math_1B_automodel_single_controller.yaml \
    loss_fn.score_centering=true \
    policy.generation.top_k=12 policy.generation.top_p=0.9 \
    policy.generation.top_logprobs=16 policy.generation.sampler_replay.enabled=true \
    policy.generation.vllm_cfg.enforce_eager=true \
    policy.generation.vllm_cfg.flat_logprobs=true \
    policy.generation.vllm_cfg.packed_capture_logprobs=true
run_test fast uv run tests/check_metrics.py tests/functional/automodel_sc_sampler/metrics.json \
    'set(data["train/score_centering_head_mass"]) == {"1", "2"}' \
    'min(data["train/score_centering_head_mass"]) > 0.999' \
    'max(data["train/token_mult_prob_error"]) < 1.05'
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_dynamic_batching_smoke.sh
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_streaming_smoke.sh
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_streaming_smoke.sh \
    policy.dynamic_batching.enabled=true \
    policy.dynamic_batching.train_mb_tokens=1024 \
    policy.dynamic_batching.logprob_mb_tokens=2048
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_dapo_smoke.sh \
    policy.dynamic_batching.enabled=true
run_test fast uv run --no-sync bash ./tests/functional/automodel_sc_full_batch_smoke.sh --lora

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
