#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
NEMO_RL_ROOT=$(realpath "$PROJECT_ROOT/../..")
# Mark the current repo as safe, since wandb fetches metadata about the repo
git config --global --add safe.directory "$NEMO_RL_ROOT"

set -euo pipefail

EXP_NAME=$(basename $0 .sh)
EXP_DIR=$SCRIPT_DIR/$EXP_NAME
LOG_DIR=$EXP_DIR/logs
PROJ_DIR=$EXP_DIR/projection
PROJ_PATH=$PROJ_DIR/xtoken_l1_smoke_special.pt
JSON_METRICS=$EXP_DIR/metrics.json
RUN_LOG=$EXP_DIR/run.log
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

rm -rf $EXP_DIR $LOG_DIR
mkdir -p $EXP_DIR $LOG_DIR $PROJ_DIR

cd "$PROJECT_ROOT"
source "$NEMO_RL_ROOT/tests/scripts/uv_lock_flag.sh"
LOCK_FLAG=$(uv_lock_flag)
uv sync $LOCK_FLAG --inexact --group test

# Step 1: build a runtime projection matrix for the (student, teacher) pair.
# Student is the YAML default (Llama-3.2-1B); teacher is scaled down from the
# YAML default (Qwen3-4B) to Qwen3-1.7B so both replicas fit on 2 GPUs.
STUDENT_MODEL=meta-llama/Llama-3.2-1B
TEACHER_MODEL=Qwen/Qwen3-1.7B
uv run $LOCK_FLAG --no-sync python -m cross_tokenizer_distillation.tools.projection_based.minimal_projection_via_multitoken \
    --student-model $STUDENT_MODEL \
    --teacher-model $TEACHER_MODEL \
    --top-k 4 \
    --enable-special-token-mapping \
    --enable-exact-match \
    --disable-reverse-pass \
    --disable-scale-trick \
    --output-filename xtoken_l1_smoke \
    --output-dir $PROJ_DIR

# Step 2: run the xtoken off-policy distillation trainer for 3 steps.
uv run $LOCK_FLAG --no-sync coverage run -a --data-file="$NEMO_RL_ROOT/tests/.coverage" --source="$PROJECT_ROOT/xtoken" \
    "$PROJECT_ROOT/run_cross_tokenizer_distillation.py" \
    teachers.0.model_name=$TEACHER_MODEL \
    teachers.0.tokenizer.name=$TEACHER_MODEL \
    cluster.gpus_per_node=2 \
    policy.train_global_batch_size=8 \
    policy.max_total_sequence_length=256 \
    teachers.0.train_global_batch_size=8 \
    teachers.0.max_total_sequence_length=256 \
    distillation.num_prompts_per_step=8 \
    distillation.max_num_steps=3 \
    teachers.0.aligner.projection_matrix_path=$PROJ_PATH \
    data.train.characters_per_sample=256 \
    logger.tensorboard_enabled=true \
    logger.log_dir=$LOG_DIR \
    $@ \
    2>&1 | tee $RUN_LOG

uv run "$NEMO_RL_ROOT/tests/json_dump_tb_logs.py" $LOG_DIR --output_path $JSON_METRICS

uv run "$NEMO_RL_ROOT/tests/check_metrics.py" $JSON_METRICS \
  'data["train/loss"]["3"] < 5'
