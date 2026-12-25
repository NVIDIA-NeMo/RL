#!/bin/bash
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source "$SCRIPT_DIR/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=2
GPUS_PER_NODE=4
STEPS_PER_RUN=2
MAX_STEPS=2
NUM_RUNS=1
NUM_MINUTES=45
# ===== END CONFIG =====

cd "$PROJECT_ROOT"
rm -rf "$CKPT_DIR"
LOG_DIR=$(mktemp -d "$LOG_DIR/run.XXXXXX")
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    +policy.draft.update_probe_enabled=true \
    grpo.max_num_steps=$MAX_STEPS \
    grpo.val_period=0 \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=false \
    logger.monitor_gpus=true \
    logger.tensorboard_enabled=true \
    checkpointing.enabled=true \
    checkpointing.save_period=1 \
    checkpointing.save_optimizer=false \
    checkpointing.checkpoint_dir="$CKPT_DIR" \
    "$@" \
    2>&1 | tee "$RUN_LOG"

grep -q "draft_update_probe=complete" "$RUN_LOG"
grep -q "Saving checkpoint for step 1..." "$RUN_LOG"
grep -q "Saving checkpoint for step 2..." "$RUN_LOG"
test -f "$CKPT_DIR/step_1/training_info.json"
test -f "$CKPT_DIR/step_1/config.yaml"
test -d "$CKPT_DIR/step_1/policy/weights"
test -f "$CKPT_DIR/step_2/training_info.json"
test -f "$CKPT_DIR/step_2/config.yaml"
test -d "$CKPT_DIR/step_2/policy/weights"

uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
uv run tests/check_metrics.py "$JSON_METRICS" \
    'set(data["train/draft_loss"]) == set(data["timing/train/weight_sync"]) == set(data["train/weight_version_lag_max"]) == {"1", "2"}' \
    'min(data["train/draft_loss"]) > 0' \
    'min(data["timing/train/weight_sync"]) > 0' \
    'max(data["train/weight_version_lag_max"]) == 0'

rm -rf "$CKPT_DIR"
