#!/bin/bash
# Lightweight e2e for examples/run_grpo_single_controller.py — exercises
# setup_single_controller + SingleControllerActor
# end-to-end. Same shape as tests/functional/grpo.sh (Qwen3-0.6B,
# 2 GPUs, a handful of steps); data_plane.enabled=true is mandatory for SC.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath $SCRIPT_DIR/../..)
# Mark the current repo as safe, since wandb fetches metadata about the repo
git config --global --add safe.directory $PROJECT_ROOT

set -eou pipefail

EXP_NAME=${EXP_NAME:-$(basename $0 .sh)}
EXP_DIR=$SCRIPT_DIR/$EXP_NAME
LOG_DIR=$EXP_DIR/logs
JSON_METRICS=$EXP_DIR/metrics.json
RUN_LOG=$EXP_DIR/run.log
SC_ENTRYPOINT=${SC_TEST_ENTRYPOINT:-$PROJECT_ROOT/examples/run_grpo_single_controller.py}
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

rm -rf $EXP_DIR $LOG_DIR
mkdir -p $EXP_DIR $LOG_DIR

cd $PROJECT_ROOT

validation_overrides=()
metric_checks=()
# Keep the recovery and refit wrappers on their own test schedules.
if [[ "$EXP_NAME" == "grpo_dp_single_controller" && -z "${SC_TEST_ENTRYPOINT:-}" && "$*" != *generation.dynamo=true* ]]; then
    validation_overrides=(
        grpo.max_num_steps=3
        grpo.val_at_start=true
        grpo.val_period=2
        grpo.val_at_end=true
        grpo.max_val_samples=2
        grpo.val_batch_size=2
        grpo.val_num_generations_per_prompt=2
        policy.generation.val_temperature=0.5
        checkpointing.enabled=true
        checkpointing.keep_top_k=null
        checkpointing.metric_name=val:pass_k
        checkpointing.save_optimizer=false
    )
    metric_checks+=(
        'set(data["validation/accuracy"]) == {"0", "2", "3"}'
        'all_finite(data["validation/accuracy"])'
    )
fi

uv run --group test coverage run -a --data-file=$PROJECT_ROOT/tests/.coverage --source=$PROJECT_ROOT/nemo_rl \
    $SC_ENTRYPOINT \
    policy.model_name=Qwen/Qwen3-0.6B \
    grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 \
    grpo.seq_logprob_error_threshold=1000 \
    policy.train_global_batch_size=8 \
    policy.train_micro_batch_size=1 \
    cluster.gpus_per_node=2 \
    grpo.max_num_steps=2 \
    logger.tensorboard_enabled=true \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=false \
    logger.monitor_gpus=false \
    checkpointing.enabled=false \
    "checkpointing.checkpoint_dir=$EXP_DIR/checkpoints" \
    data_plane.enabled=true \
    data_plane.impl=transfer_queue \
    data_plane.backend=simple \
    async_rl.sampler.name=in_order \
    async_rl.sampler.max_lookahead_versions=0 \
    async_rl.min_groups_for_streaming_train=2 \
    async_rl.max_inflight_prompts=2 \
    async_rl.max_buffered_rollouts=2 \
    "${validation_overrides[@]}" \
    "$@" \
    2>&1 | tee $RUN_LOG

if [[ "${RUN_CONVERGENCE_CHECKS:-1}" == "1" ]]; then
    metric_checks+=(
        'max(data["train/num_masked_seqs_by_logprob_error"]) == 0'
        'max(data["train/max_seq_mult_prob_error"]) < 1000'
        'max(data["train/gen_kl_error"]) < 0.002'
        'min(data["train/probs_ratio_clamped_min"]) > 0.79'
        'max(data["train/probs_ratio_clamped_min"]) < 1.21'
        'min(data["train/probs_ratio_clamped_max"]) > 0.79'
        'max(data["train/probs_ratio_clamped_max"]) < 1.21'
    )
fi

if (( ${#metric_checks[@]} > 0 )); then
    uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
    uv run tests/check_metrics.py "$JSON_METRICS" "${metric_checks[@]}"
fi

if [[ "$*" == *generation.dynamo=true* ]]; then
    bash $SCRIPT_DIR/check_dynamo_overlay.sh $RUN_LOG
fi
