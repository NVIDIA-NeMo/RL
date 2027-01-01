#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
NEMO_RL_ROOT=$(realpath "$PROJECT_ROOT/../..")
# Mark the current repo as safe, since wandb fetches metadata about the repo
git config --global --add safe.directory "$NEMO_RL_ROOT"

EXP_NAME=$(basename "$0" .sh)
EXP_DIR="$SCRIPT_DIR/$EXP_NAME"
DATA_PATH="$PROJECT_ROOT/tests/functional/test_data/xtoken_native_chat.jsonl"
LOG_DIR="$EXP_DIR/logs"
PROJ_DIR="$EXP_DIR/projection"
PROJ_PATH="$PROJ_DIR/smol_qwen_special.pt"
JSON_METRICS="$EXP_DIR/metrics.json"
RUN_LOG="$EXP_DIR/run.log"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

rm -rf "$EXP_DIR"
mkdir -p "$LOG_DIR" "$PROJ_DIR"

cd "$PROJECT_ROOT"
source "$NEMO_RL_ROOT/tests/scripts/uv_lock_flag.sh"
LOCK_FLAG=$(uv_lock_flag)
uv sync $LOCK_FLAG --inexact --group test

# Step 1: build the projection for the distinct SmolLM2 student vocabulary.
uv run $LOCK_FLAG --no-sync python -m cross_tokenizer_distillation.tools.projection_based.minimal_projection_via_multitoken \
    --student-model HuggingFaceTB/SmolLM2-135M-Instruct \
    --teacher-model Qwen/Qwen3-4B \
    --top-k 4 \
    --enable-special-token-mapping \
    --enable-exact-match \
    --disable-reverse-pass \
    --disable-scale-trick \
    --output-filename smol_qwen \
    --output-dir "$PROJ_DIR"

# Step 2: train for three steps on the checked-in multi-turn conversations.
uv run $LOCK_FLAG --no-sync coverage run -a --data-file="$NEMO_RL_ROOT/tests/.coverage" --source="$PROJECT_ROOT/xtoken" \
    run_cross_tokenizer_distillation.py \
    --config configs/xtoken_native_chat.yaml \
    policy.tokenizer.chat_template="$NEMO_RL_ROOT/examples/chat_templates/qwen3_history.jinja" \
    teachers.0.tokenizer.chat_template="$NEMO_RL_ROOT/examples/chat_templates/qwen3_history.jinja" \
    teachers.0.aligner.projection_matrix_path="$PROJ_PATH" \
    data.train.data_path="$DATA_PATH" \
    logger.log_dir="$LOG_DIR" \
    "$@" \
    2>&1 | tee "$RUN_LOG"

# Step 3: verify that at least three training steps produced finite losses.
uv run "$NEMO_RL_ROOT/tests/json_dump_tb_logs.py" "$LOG_DIR" --output_path "$JSON_METRICS"
uv run "$NEMO_RL_ROOT/tests/check_metrics.py" "$JSON_METRICS" \
    'len(data["train/loss"]) >= 3' \
    'all_finite(data["train/loss"])'
