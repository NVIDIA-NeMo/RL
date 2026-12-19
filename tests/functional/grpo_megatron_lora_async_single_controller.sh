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

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
EXP_DIR="$SCRIPT_DIR/grpo_megatron_lora_async_single_controller"
LOG_DIR="$EXP_DIR/logs"
JSON_METRICS="$EXP_DIR/metrics.json"
RUN_LOG="$EXP_DIR/run.log"
PROBE_RUN_LOG="$EXP_DIR/refit_probe.log"
PROBE_RESULT_JSON="$EXP_DIR/refit_probe_result.json"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

rm -rf "$EXP_DIR"
mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

# One batch of lookahead matches the legacy async test's trajectory-age limit.
# The in-order sampler still delivers eight complete prompt groups per update.
COMMON_ARGS=(
    --config examples/configs/grpo_math_1B_megatron_single_controller.yaml
    policy.model_name=Qwen/Qwen2.5-0.5B
    policy.precision=bfloat16
    policy.megatron_cfg.peft.enabled=true
    policy.megatron_cfg.peft.dim=32
    policy.train_global_batch_size=32
    policy.train_micro_batch_size=1
    policy.logprob_batch_size=32
    policy.generation.backend=vllm
    policy.generation.lora_refit_mode=merged
    policy.generation.colocated.enabled=false
    policy.generation.colocated.resources.gpus_per_node=1
    policy.generation.colocated.resources.num_nodes=1
    policy.generation.vllm_cfg.async_engine=true
    cluster.gpus_per_node=2
    grpo.num_prompts_per_step=8
    grpo.num_generations_per_prompt=4
    data.shuffle=false
    loss_fn.use_importance_sampling_correction=true
    async_rl.sampler.name=in_order
    async_rl.sampler.max_lookahead_versions=1
    async_rl.min_groups_for_streaming_train=8
    async_rl.max_inflight_prompts=16
    async_rl.max_buffered_rollouts=16
    checkpointing.enabled=false
    logger.wandb_enabled=false
)

run_sc() {
    local entrypoint=$1 log_file=$2
    shift 2
    uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage" --source="$PROJECT_ROOT/nemo_rl" \
        "$entrypoint" "${COMMON_ARGS[@]}" "$@" 2>&1 | tee "$log_file"
}

# The convergence recipe's warmup updates are too small to separate backend BF16
# rounding from refit error. Use one larger update with zero lookahead so the
# withheld and post-refit checks score on an idle rollout engine.
# Uniform-reward groups also give zero GRPO advantage. For the probe only,
# replace them with real rollouts, failing if 32 batches cannot fill the step.
# The three-step reward and KL checks below still use unfiltered sampling.
SC_LORA_REFIT_PROBE_RESULT_PATH="$PROBE_RESULT_JSON" \
    run_sc tests/functional/_sc_lora_refit_probe.py "$PROBE_RUN_LOG" \
    grpo.max_num_steps=1 \
    grpo.use_dynamic_sampling=true \
    grpo.dynamic_sampling_max_gen_batches=32 \
    async_rl.sampler.max_lookahead_versions=0 \
    policy.megatron_cfg.optimizer.lr=0.0005 \
    policy.megatron_cfg.scheduler.lr_warmup_iters=0 \
    policy.generation.worker_extension_cls_fqn=tests.functional._sc_lora_refit_vllm.ScoringVllmWorker \
    rollout_checkpointing.trace=true \
    logger.log_dir="$EXP_DIR/refit_probe" \
    "$@"

uv run --no-sync python -c '
import json, pathlib, sys
result = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
assert result.get("lora_refit_probe_passed") is True, result
assert result.get("train_steps", 0) >= 1, result
assert result.get("trainer_version", 0) >= 1, result
' "$PROBE_RESULT_JSON"

run_sc examples/run_single_controller.py "$RUN_LOG" \
    grpo.max_num_steps=3 \
    logger.tensorboard_enabled=true \
    logger.log_dir="$LOG_DIR" \
    "$@"

uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"

# Megatron reports grad_norm after optimizer.step(), not for skipped SC steps.
uv run tests/check_metrics.py "$JSON_METRICS" \
    'sorted(data["train/skipped_step"]) == ["1", "2", "3"]' \
    'max(data["train/skipped_step"]) == 0' \
    'sorted(data["train/grad_norm"]) == ["1", "2", "3"]' \
    'all_finite(data["train/grad_norm"])' \
    'sorted(data["train/reward"]) == ["1", "2", "3"]' \
    'all_finite(data["train/reward"])' \
    'max(data["train/reward"]) > 0.03' \
    'sorted(data["train/gen_kl_error"]) == ["1", "2", "3"]' \
    'all_finite(data["train/gen_kl_error"])' \
    'max(data["train/gen_kl_error"]) < 0.001'
