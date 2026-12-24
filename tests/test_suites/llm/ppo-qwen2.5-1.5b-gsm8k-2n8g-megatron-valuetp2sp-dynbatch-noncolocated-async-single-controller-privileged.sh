#!/bin/bash
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=2
STEPS_PER_RUN=40
MAX_STEPS=40
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))  # Round up
NUM_MINUTES=40
# ===== END CONFIG =====

exit_if_max_steps_reached

# Run the experiment
cd $PROJECT_ROOT
uv run examples/run_single_controller.py \
    --config $CONFIG_PATH \
    ppo.max_num_steps=$MAX_STEPS \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name=$EXP_NAME \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    checkpointing.enabled=True \
    checkpointing.checkpoint_dir=$CKPT_DIR \
    data_plane.observability.verify_tensor_hash=True \
    $@ \
    2>&1 | tee $RUN_LOG

# The critic came up, and the policy refits across clusters (non-colocated
# generation). The legacy script's "Separate PPO clusters initialized" and
# "Using GAE advantage estimator" are printed by ppo.py only.
grep -q "Value init:" $RUN_LOG
grep -q "weight_sync=CollectiveWeightSynchronizer" $RUN_LOG

# Convert tensorboard logs to json
uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

# Only run metrics if the target step is reached
if [[ $(jq 'to_entries | .[] | select(.key == "train/loss") | .value | keys | map(tonumber) | max' $JSON_METRICS) -ge $MAX_STEPS ]]; then
    uv run tests/check_metrics.py $JSON_METRICS \
        'median(data["train/token_mult_prob_error"]) < 1.1' \
        'data["train/token_mult_prob_error"]["40"] < 1.1' \
        'median(data["train/max_seq_mult_prob_error"]) < 1.2' \
        'len(data["train/critic/loss"]) == 40' \
        'max(data["train/critic/loss"]) < 1.5' \
        'mean(data["train/critic/explained_var"], range_start=-10) > 0.5' \
        'mean(data["train/reward"], range_start=-10) > 0.75' \
        'len(data["train/privilege/n_instances"]) == 40' \
        'min(data["train/privilege/n_instances"]) > 0' \
        'max(data["train/privilege/frac_truncated"]) == 0' \
        'len(data["train/critic/privilege_prefix_tokens"]) == 40' \
        'min(data["train/critic/privilege_prefix_tokens"]) > 0' \
        'max({**data.get("data_plane/cluster/step/hash/mismatches", {}), **data.get("data_plane/driver/step/hash/mismatches", {})}) == 0' \
        'max({**data.get("data_plane/cluster/step/hash/rows_checked", {}), **data.get("data_plane/driver/step/hash/rows_checked", {})}) > 0'

    # Clean up checkpoint directory after successful run to save space.
    rm -rf "$CKPT_DIR"
fi
