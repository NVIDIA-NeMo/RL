#!/bin/bash
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source $SCRIPT_DIR/common.env

# ===== BEGIN CONFIG =====
NUM_NODES=1
STEPS_PER_RUN=100
MAX_STEPS=100
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))  # Round up
NUM_MINUTES=60
STUDENT_MODEL=meta-llama/Llama-3.2-1B
TEACHER0_MODEL=Qwen/Qwen3-4B            # cross-tokenizer (P-KL via projection)
TEACHER1_MODEL=meta-llama/Llama-3.2-3B  # same tokenizer/vocab as student
# ===== END CONFIG =====

exit_if_max_steps_reached

cd "$PROJECT_ROOT"
source "$NEMO_RL_ROOT/tests/scripts/uv_lock_flag.sh"
LOCK_FLAG=$(uv_lock_flag)
uv sync $LOCK_FLAG --inexact --group test

# Build teacher0's (student, teacher) runtime projection matrix on the fly from
# the HF tokenizer pair, so this test carries no binary dependency.
PROJ_DIR=$EXP_DIR/projection
mkdir -p $PROJ_DIR
PROJ_PATH=$PROJ_DIR/xtoken_nightly_special.pt
if [[ ! -f $PROJ_PATH ]]; then
  uv run $LOCK_FLAG --no-sync python -m cross_tokenizer_distillation.tools.projection_based.minimal_projection_via_multitoken \
      --student-model $STUDENT_MODEL \
      --teacher-model $TEACHER0_MODEL \
      --top-k 4 \
      --enable-special-token-mapping \
      --enable-exact-match \
      --disable-reverse-pass \
      --disable-scale-trick \
      --output-filename xtoken_nightly \
      --output-dir $PROJ_DIR
fi

# Run the experiment.
uv run $LOCK_FLAG --no-sync run_cross_tokenizer_distillation.py \
    --config $CONFIG_PATH \
    distillation.max_num_steps=$MAX_STEPS \
    teachers.0.aligner.projection_matrix_path=$PROJ_PATH \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name=$EXP_NAME \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    checkpointing.enabled=False \
    $@ \
    2>&1 | tee $RUN_LOG

# Convert tensorboard logs to json
uv run "$NEMO_RL_ROOT/tests/json_dump_tb_logs.py" $LOG_DIR --output_path $JSON_METRICS

# Only run metrics if the target step is reached
if [[ $(jq 'to_entries | .[] | select(.key == "train/loss") | .value | keys | map(tonumber) | max' $JSON_METRICS) -ge $MAX_STEPS ]]; then
    uv run "$NEMO_RL_ROOT/tests/check_metrics.py" $JSON_METRICS \
        'data["train/loss"]["1"] < 2.0' \
        'mean(data["train/loss"], -5, -1) < 1.1' \
        'mean(data["train/loss"], -5, -1) < 0.6 * data["train/loss"]["1"]' \
        'mean(data["train/accuracy"], -5, -1) > 0.83' \
        'mean(data["train/kl_loss_t0"], -5, -1) < 0.32' \
        'mean(data["train/kl_loss_t1"], -5, -1) > 0.08' \
        'mean(data["train/kl_loss_t1"], -5, -1) < 0.17' \
        'data["validation/kl_loss"]["100"] < 0.052' \
        'data["validation/kl_loss"]["100"] < 0.72 * data["validation/kl_loss"]["0"]' \
        'max(data["ray/node.0.gpu.0.mem_gb"]) < 35'
fi
