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

# Two-process token-capture recovery: preserve one sealed sibling in TQ and
# redispatch only its unfinished peer after restoring the step checkpoint.
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_sibling_recovery.sh
# The same two-process recovery through Megatron generation, which stages
# deltas from MCore rather than the vLLM worker. The vLLM run above cannot
# cover that custody path.
run_test fast env SC_SIBLING_RECOVERY_GENERATION_BACKEND=megatron uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_sibling_recovery.sh
run_test fast env SC_SIBLING_RECOVERY_ADV_ESTIMATOR=gdpo uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_sibling_recovery.sh
# Two-process Gym turn-level recovery against a stateful Workplace Assistant
# server: a restored episode resumes on its Gym instance as its next attempt.
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_turn_recovery.sh
# Gym-v2 active-decode recovery: checkpoint a nonterminal vLLM prefix, restart
# the process, restore that exact prefix, and generate only its remaining tail.
# Three launches on 2 GPUs: an uninterrupted reference, the interrupted run and
# the recovery (7-9 minutes locally).
# Score centering with sampler replay: each cut also stages the sampler top-k,
# and a resumed row trains with it. Score centering needs token-level IS on full
# logits, so this turns off the config's GSPO and the fused linear logprobs.
# Two HTTP frontends: the restored calls include one that the frontend Gym's
# cut reached had to ask the other frontend to cut. Two writer actors per
# frontend split each cut write between them. Each frontend packs
# the sampler top-k it serves (packed_capture_logprobs).
run_test fast uv run --no-sync bash ./tests/functional/grpo_async_gym_single_controller_prefix_recovery.sh ++policy.generation.vllm_cfg.http_api_server_count=2 ++policy.generation.vllm_cfg.flat_logprobs=true ++policy.generation.vllm_cfg.packed_capture_logprobs=true ++rollout_recovery.prefix_writers=2 ++policy.generation.top_logprobs=4 ++loss_fn.score_centering=true ++policy.generation.sampler_replay.enabled=true ++policy.generation.top_k=4 ++loss_fn.force_on_policy_ratio=false loss_fn.sequence_level_importance_ratios=false loss_fn.normalization=global_token_mean loss_fn.reference_policy_kl_penalty=0 grpo.skip_reference_policy_logprobs_calculation=true policy.sequence_packing.enabled=false ++policy.megatron_cfg.use_fused_linear_logprobs=false policy.logprob_chunk_size=128
# The same active-decode recovery with MoE router replay, on a tiny random MoE:
# each restored call must stage the routes it restored for training.
run_test fast uv run --no-sync bash ./tests/functional/grpo_router_replay_prefix_recovery_single_controller_1n2g.sh
# Trainer initialized from checkpointing.load.pretrained_checkpoint (megatron_bridge,
# then megatron_lm) holding weights that differ from policy.model_name's.
run_test fast uv run --no-sync bash ./tests/functional/grpo_megatron_mbridge_restore_single_controller.sh

cd ${PROJECT_ROOT}/tests
if compgen -G ".coverage*" > /dev/null; then
    coverage combine .coverage*
fi
