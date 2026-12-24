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

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=2
GPUS_PER_NODE=4
STEPS_PER_RUN=20
MAX_STEPS=20
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=100
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "$PROJECT_ROOT"
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=true \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="$EXP_NAME" \
    checkpointing.checkpoint_dir="$CKPT_DIR" \
    "$@" 2>&1 | tee "$RUN_LOG"

uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
# Use the NanoV3 MoE LoRA nightly's KL and reward bounds for merged refit.
uv run tests/check_metrics.py "$JSON_METRICS" \
    "set(data[\"train/loss\"]) == {str(i) for i in range(1, $MAX_STEPS + 1)}" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'max(data["train/weight_version_lag_max"]) == 0' \
    'max(data["train/num_masked_seqs_by_logprob_error"]) == 0' \
    'mean(data["train/gen_kl_error"]) < 0.02' \
    'max(data["train/reward"]) > 0.05'

POLICY_DIR="$CKPT_DIR/step_$MAX_STEPS/policy"
test -d "$POLICY_DIR/optimizer"
test -s "$POLICY_DIR/weights/model/adapter_config.json"
uv run python - "$POLICY_DIR/weights/model/adapter_model.safetensors" <<'PY'
import sys

from safetensors import safe_open

# Both B factors start at zero. A successful run with only attention updates would miss expert LoRA.
with safe_open(sys.argv[1], framework="pt", device="cpu") as adapter:
    for suffix in (".self_attn.q_proj.lora_B.weight", ".mlp.experts.lora_down_B"):
        if not any(
            0 < adapter.get_tensor(key).abs().amax().item() < float("inf")
            for key in adapter.keys() if key.endswith(suffix)
        ):
            raise SystemExit(f"No updated LoRA weights ending in {suffix}")
PY

rm -rf "$CKPT_DIR"
