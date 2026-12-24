#!/bin/bash
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=4
GPUS_PER_NODE=4
SEGMENT_SIZE=2
STEPS_PER_RUN=10
MAX_STEPS=10
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))  # Round up
# ~25 min startup (30B load + MXFP8 CUDA-graph warmup) + 10 sync steps; until measured.
NUM_MINUTES=120
# ===== END CONFIG =====

exit_if_max_steps_reached

# Run the experiment
cd $PROJECT_ROOT
uv run examples/run_grpo.py \
    --config $CONFIG_PATH \
    grpo.max_num_steps=$MAX_STEPS \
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
uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

# Only run metrics if the target step is reached
if [[ $(jq 'to_entries | .[] | select(.key == "train/loss") | .value | keys | map(tonumber) | max' $JSON_METRICS) -ge $MAX_STEPS ]]; then
    # Refit-timing proofs (setup sync + post-update transfers ran) plus the
    # MXFP8 quantization-delta band: raw rollout logprobs vs BF16 recompute.
    # The final-step value is a few-token exponential mean that can spike
    # (FlashInfer 0.7.2 fused MoE numerics); median and KL catch drift.
    uv run tests/check_metrics.py $JSON_METRICS \
        'min(data["timing/setup/weight_sync_time_s"]) > 0' \
        'min(data["timing/train/prepare_for_generation/transfer_and_update_weights"]) > 0' \
        'max(data["train/gen_kl_error"]) < 0.15' \
        'median(data["train/token_mult_prob_error"]) < 1.5' \
        "data['train/token_mult_prob_error']['${MAX_STEPS}'] < 3.0" \
        'max(data["train/reward"]) > 0.0' \
        'median(data["timing/train/total_step_time"]) < 48'

    # Generation CUDA graphs must actually engage under MXFP8.
    if ! grep -Eq "cuda graph warmup" $RUN_LOG; then
        echo "FAIL: 'cuda graph warmup' not found in run log (generation CUDA graphs not engaged)"
        exit 1
    fi
fi
