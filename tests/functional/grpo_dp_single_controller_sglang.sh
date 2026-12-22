#!/bin/bash
# SC training smoke with SGLang generation: examples/run_single_controller.py on
# examples/configs/grpo_math_1B_sglang_single_controller.yaml (Megatron trainer on one
# GPU, one SGLang engine on the other). Same shape and metric gates as
# grpo_dp_single_controller.sh, plus the logprob gate of the legacy
# grpo_sglang_async.sh; the generation handle is pickled into the
# SingleControllerActor, which is the SGLang-specific path this exercises.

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
SC_ENTRYPOINT=${SC_TEST_ENTRYPOINT:-$PROJECT_ROOT/examples/run_single_controller.py}
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

rm -rf $EXP_DIR $LOG_DIR
mkdir -p $EXP_DIR $LOG_DIR

cd $PROJECT_ROOT
uv run --group test coverage run -a --data-file=$PROJECT_ROOT/tests/.coverage --source=$PROJECT_ROOT/nemo_rl \
    $SC_ENTRYPOINT \
    --config $PROJECT_ROOT/examples/configs/grpo_math_1B_sglang_single_controller.yaml \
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
    data_plane.enabled=true \
    data_plane.impl=transfer_queue \
    data_plane.backend=simple \
    async_rl.sampler.name=in_order \
    async_rl.sampler.max_lookahead_versions=0 \
    async_rl.min_groups_for_streaming_train=2 \
    async_rl.max_inflight_prompts=2 \
    async_rl.max_buffered_rollouts=2 \
    $@ \
    2>&1 | tee $RUN_LOG

# With fault tolerance on, the controller actor's monitor must start, probe and stop. A
# monitor that never probes or never stops does not fail the run, so check its log.
if [[ " ${*,,} " == *"use_fault_tolerance=true"* ]]; then
    FT_LOG=$(sed 's/\x1b\[[0-9;]*m//g' $RUN_LOG | sed -n '/SingleControllerActor.*RolloutHealthMonitor started/,$p')
    if ! grep -q '"GET /health_generate HTTP/1.1" 200' <<< "$FT_LOG"; then
        echo "FT check failed: the controller actor's monitor never started or never probed"
        exit 1
    fi
    if ! grep -q 'SingleControllerActor.*RolloutHealthMonitor stopped\.' <<< "$FT_LOG"; then
        echo "FT check failed: the controller actor's monitor did not stop at teardown"
        exit 1
    fi
    # A refit's liveness check kills an engine without logging "Health check failed".
    if grep -qE 'Error stopping generation fault tolerance|Health check failed for rollout engine|SingleControllerActor.*Killing server group' <<< "$FT_LOG"; then
        echo "FT check failed: the monitor did not stop cleanly or killed an engine"
        exit 1
    fi
fi

if [[ "${RUN_CONVERGENCE_CHECKS:-1}" == "1" ]]; then
    uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

    uv run tests/check_metrics.py $JSON_METRICS \
        'max(data["train/token_mult_prob_error"]) < 1.05' \
        'max(data["train/num_masked_seqs_by_logprob_error"]) == 0' \
        'max(data["train/max_seq_mult_prob_error"]) < 1000' \
        'max(data["train/gen_kl_error"]) < 0.002' \
        'min(data["train/probs_ratio_clamped_min"]) > 0.79' \
        'max(data["train/probs_ratio_clamped_min"]) < 1.21' \
        'min(data["train/probs_ratio_clamped_max"]) > 0.79' \
        'max(data["train/probs_ratio_clamped_max"]) < 1.21'
fi
