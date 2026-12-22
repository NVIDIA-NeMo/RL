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

# SingleController sibling of grpo_megatron_mbridge_restore.sh: the SC trainer
# starts from checkpointing.pretrained_checkpoint in both supported formats.
#
# Phase 1: run SC on DONOR_MODEL to force its HF->megatron-bridge conversion.
# Phase 2: run SC on MODEL_NAME with pretrained_checkpoint pointing at that
#          bridge checkpoint (provider format, format=megatron_bridge).
# Phase 3: convert the bridge iter dir to MLM format and re-run with
#          format=megatron_lm.
# Phase 4: import DONOR_MODEL through Megatron-Bridge's builder path
#          (run_config.yaml with _builder_) and re-run with format=megatron_bridge.
#
# Unlike the legacy test, the checkpoint does not hold the policy model's own
# weights: DONOR_MODEL has MODEL_NAME's architecture but different weights, and
# vLLM starts from MODEL_NAME's HF weights. Restoring an identical copy would
# pass even if the setting were ignored. Here each restore phase must show
#   - the trainer loading the pretrained path (and never MODEL_NAME's own
#     conversion), and
#   - generation agreeing with training (token_mult_prob_error), which holds
#     only if the initial refit delivered the loaded weights to vLLM.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath $SCRIPT_DIR/../..)
source "$SCRIPT_DIR/_mbridge_restore_helpers.sh"
git config --global --add safe.directory $PROJECT_ROOT

set -eou pipefail

EXP_NAME=$(basename $0 .sh)
EXP_DIR=$SCRIPT_DIR/$EXP_NAME
LOG_DIR=$EXP_DIR/logs
RUN_LOG=$EXP_DIR/run.log
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

rm -rf $EXP_DIR $LOG_DIR
mkdir -p $EXP_DIR $LOG_DIR

MODEL_NAME="Qwen/Qwen3-0.6B-Base"
DONOR_MODEL="Qwen/Qwen3-0.6B"
EXEMPLAR_CONFIG="$PROJECT_ROOT/examples/configs/grpo_math_1B_megatron_single_controller.yaml"

# Resolve the megatron checkpoint base directory using the same logic as
# get_megatron_checkpoint_dir(), so we can locate the bridge checkpoints.
if [[ -n "${NRL_MEGATRON_CHECKPOINT_DIR:-}" ]]; then
    MEGATRON_CKPT_BASE="$NRL_MEGATRON_CHECKPOINT_DIR"
elif [[ -n "${HF_HOME:-}" ]]; then
    MEGATRON_CKPT_BASE="$HF_HOME/nemo_rl"
else
    MEGATRON_CKPT_BASE="$HOME/.cache/huggingface/nemo_rl"
fi
# Conversions are keyed by the Megatron-Bridge build (see get_megatron_conversion_cache_tag()).
# The driver environment has no Megatron-Bridge, so point it at the checked-out source.
MBRIDGE_TAG=$(cd "$PROJECT_ROOT" && \
    PYTHONPATH="$PROJECT_ROOT/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/src:${PYTHONPATH:-}" \
    uv run --no-sync python -c \
    "from nemo_rl.models.policy.utils import get_megatron_conversion_cache_tag as t; print(t())")
BRIDGE_CKPT="${MEGATRON_CKPT_BASE}/${DONOR_MODEL}__${MBRIDGE_TAG}/iter_0000000"

cd $PROJECT_ROOT

COMMON_OVERRIDES=(
    grpo.num_prompts_per_step=2
    grpo.num_generations_per_prompt=4
    # SC trains one optimizer step per rollout batch.
    policy.train_global_batch_size=8
    policy.logprob_batch_size=4
    policy.train_micro_batch_size=1
    cluster.gpus_per_node=2
    async_rl.sampler.name=in_order
    async_rl.sampler.max_lookahead_versions=0
    async_rl.min_groups_for_streaming_train=2
    async_rl.max_inflight_prompts=2
    async_rl.max_buffered_rollouts=2
    logger.wandb_enabled=false
    logger.monitor_gpus=true
    checkpointing.enabled=false
)

# ---------------------------------------------------------------------------
# Phase 1: SC run on DONOR_MODEL — triggers its HF→bridge conversion.
# ---------------------------------------------------------------------------
echo "[INFO] Phase 1: SC run on ${DONOR_MODEL} (triggers HF→bridge conversion)"
uv run --no-sync coverage run -a --data-file=$PROJECT_ROOT/tests/.coverage --source=$PROJECT_ROOT/nemo_rl \
    $PROJECT_ROOT/examples/run_single_controller.py \
    --config "$EXEMPLAR_CONFIG" \
    policy.model_name="$DONOR_MODEL" \
    "${COMMON_OVERRIDES[@]}" \
    grpo.max_num_steps=1 \
    logger.tensorboard_enabled=false \
    logger.log_dir=$LOG_DIR/phase1 \
    $@ \
    2>&1 | tee $RUN_LOG

if [[ ! -f "${BRIDGE_CKPT}/run_config.yaml" ]]; then
    echo "[ERROR] Bridge checkpoint not found at ${BRIDGE_CKPT} after phase 1." \
         "Expected run_config.yaml to exist."
    exit 1
fi
echo "[INFO] Bridge checkpoint verified at ${BRIDGE_CKPT}"

# Capture the script's extra CLI args for use inside run_restore_phase.
EXTRA_OVERRIDES=("$@")

# run_restore_phase <log-subdir> <metrics-json> <pretrained-path> <format>
run_restore_phase() {
    local log_subdir=$1
    local metrics_json=$2
    local pretrained_path=$3
    local fmt=$4
    local phase_log="$EXP_DIR/$(basename $log_subdir).log"

    # Place the temp config under EXP_DIR so it's cleaned up by the next run's rm -rf.
    local temp_config="$EXP_DIR/$(basename $log_subdir).yaml"
    cat > "$temp_config" << YAML
defaults: ${EXEMPLAR_CONFIG}
checkpointing:
  pretrained_checkpoint:
    path: "${pretrained_path}"
    format: ${fmt}
YAML

    uv run --no-sync coverage run -a --data-file=$PROJECT_ROOT/tests/.coverage --source=$PROJECT_ROOT/nemo_rl \
        $PROJECT_ROOT/examples/run_single_controller.py \
        --config "$temp_config" \
        policy.model_name="$MODEL_NAME" \
        "${COMMON_OVERRIDES[@]}" \
        grpo.max_num_steps=2 \
        logger.tensorboard_enabled=true \
        logger.log_dir=$log_subdir \
        "${EXTRA_OVERRIDES[@]}" \
        2>&1 | tee $phase_log | tee -a $RUN_LOG

    assert_policy_and_ref_loaded_checkpoint "$phase_log" "$fmt" "$pretrained_path"

    uv run --no-sync tests/json_dump_tb_logs.py $log_subdir --output_path $metrics_json

    uv run --no-sync tests/check_metrics.py $metrics_json \
        'len(data["train/token_mult_prob_error"]) == 2' \
        'max(data["train/token_mult_prob_error"]) < 1.05' \
        'min(data["train/probs_ratio_clamped_min"]) > 0.79' \
        'max(data["train/probs_ratio_clamped_min"]) < 1.21' \
        'min(data["train/probs_ratio_clamped_max"]) > 0.79' \
        'max(data["train/probs_ratio_clamped_max"]) < 1.21'
}

# ---------------------------------------------------------------------------
# Phase 2: restore from the megatron-bridge checkpoint produced in phase 1.
# ---------------------------------------------------------------------------
echo "[INFO] Phase 2: restore from megatron-bridge checkpoint"
run_restore_phase \
    "$LOG_DIR/phase2_mbridge" \
    "$EXP_DIR/metrics_phase2_mbridge.json" \
    "$BRIDGE_CKPT" \
    "megatron_bridge"

# ---------------------------------------------------------------------------
# Phase 3: convert the bridge iter dir to MLM format and load via format=megatron_lm.
# The conversion strips run_config.yaml and injects an args Namespace into
# common.pt — see tests/functional/_bridge_to_mlm_helper.py for details.
# ---------------------------------------------------------------------------
echo "[INFO] Phase 3: convert bridge → MLM and restore"
MLM_CKPT="$EXP_DIR/mlm_ckpt/iter_0000000"
BUILDER_CKPT_ROOT="$EXP_DIR/mbridge_builder_ckpt"
BUILDER_CKPT="$BUILDER_CKPT_ROOT/iter_0000000"
trap 'rm -rf "$EXP_DIR/mlm_ckpt" "$BUILDER_CKPT_ROOT"' EXIT
# Current torch_dist checkpoints store common state through MCore, so the
# converter needs the checked-out Megatron-LM package on its import path.
MEGATRON_LM_SRC="$PROJECT_ROOT/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM"
PYTHONPATH="$MEGATRON_LM_SRC:${PYTHONPATH:-}" \
uv run --no-sync python "$SCRIPT_DIR/_bridge_to_mlm_helper.py" \
    --bridge-iter-dir "$BRIDGE_CKPT" \
    --mlm-iter-dir "$MLM_CKPT"

if [[ -f "$MLM_CKPT/run_config.yaml" ]]; then
    echo "[ERROR] $MLM_CKPT/run_config.yaml should not exist after conversion."
    exit 1
fi
if [[ ! -f "$MLM_CKPT/common.pt" || ! -f "$MLM_CKPT/metadata.json" ]]; then
    echo "[ERROR] Converted MLM checkpoint at $MLM_CKPT is missing common.pt or metadata.json."
    exit 1
fi

run_restore_phase \
    "$LOG_DIR/phase3_mlm" \
    "$EXP_DIR/metrics_phase3_mlm.json" \
    "$MLM_CKPT" \
    "megatron_lm"

# ---------------------------------------------------------------------------
# Phase 4: import DONOR_MODEL via Bridge's builder path and restore via format=megatron_bridge.
# ---------------------------------------------------------------------------
echo "[INFO] Phase 4: import builder-format bridge checkpoint and restore"
import_mbridge_builder_checkpoint "$DONOR_MODEL" "$BUILDER_CKPT_ROOT"

run_restore_phase \
    "$LOG_DIR/phase4_mbridge_builder" \
    "$EXP_DIR/metrics_phase4_mbridge_builder.json" \
    "$BUILDER_CKPT" \
    "megatron_bridge"
