#!/bin/bash
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
source "${SCRIPT_DIR}/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=1
GPUS_PER_NODE=8
STEPS_PER_RUN=4
MAX_STEPS=4
NUM_RUNS=1
NUM_MINUTES=60
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "${PROJECT_ROOT}"
AGENT_PATH="${PROJECT_ROOT}/3rdparty/Gym-workspace/Gym/responses_api_agents/simple_agent/forest_terminal_nightly.py"
test ! -e "${AGENT_PATH}"
cp "${PROJECT_ROOT}/tests/functional/_forest_terminal_agent.py" "${AGENT_PATH}"
trap 'rm -f "${AGENT_PATH}"' EXIT
DATA_PATH="${EXP_DIR}/forest_terminal.jsonl"
jq -nc 'range(0;32) | {responses_create_params: {input: [{role: "user", content: "What is 2 + 3? Give a numeric answer."}]}, expected_answer: "5", agent_ref: {type: "responses_api_agents", name: "forest_terminal_agent"}}' > "${DATA_PATH}"
rm -rf "${CKPT_DIR}"

for run_spec in "run1 2 1 2" "run2 4 3 4"; do
    read -r run steps first_step last_step <<< "${run_spec}"
    export FOREST_TERMINAL_EVENTS="${EXP_DIR}/${run}-terminal-events.jsonl"
    rm -f "${FOREST_TERMINAL_EVENTS}"
    uv run tests/functional/_forest_terminal_nightly.py \
        --config "${CONFIG_PATH}" \
        ppo.max_num_steps="${steps}" \
        logger.log_dir="${LOG_DIR}/${run}" \
        logger.wandb_enabled=True \
        logger.wandb.project=nemo-rl \
        logger.wandb.name="${EXP_NAME}_${run}" \
        logger.tensorboard_enabled=True \
        checkpointing.enabled=True \
        checkpointing.checkpoint_dir="${CKPT_DIR}" \
        checkpointing.metric_name=null \
        checkpointing.save_period=1 \
        ++checkpointing.save_data_plane=true \
        data.train.data_path="${DATA_PATH}" \
        data.validation.data_path="${DATA_PATH}" \
        "$@" 2>&1 | tee "${EXP_DIR}/${run}.log"
    FOREST_TERMINAL_VERIFY=1 uv run tests/functional/_forest_terminal_nightly.py \
        --events "${FOREST_TERMINAL_EVENTS}" --log-dir "${LOG_DIR}/${run}" \
        --steps "${first_step}" "${last_step}"
    uv run tests/json_dump_tb_logs.py "${LOG_DIR}/${run}" \
        --output_path "${EXP_DIR}/metrics_${run}.json"
    uv run tests/check_metrics.py "${EXP_DIR}/metrics_${run}.json" \
        'len(data["train/critic/loss"]) == 2' \
        'len(data["train/loss"]) >= 1' \
        'min(data["train/finalize/segments_dropped_by_cap"]) > 0' \
        'min(data["train/global_valid_seqs"]) == 8'
    test -d "${CKPT_DIR}/step_${steps}/policy/weights"
    test -d "${CKPT_DIR}/step_${steps}/value/weights"
    test -d "${CKPT_DIR}/step_${steps}/data_plane"
done
grep -q "Restoring replay buffer metadata" "${EXP_DIR}/run2.log"
cp "${EXP_DIR}/metrics_run2.json" "${JSON_METRICS}"
rm -rf "${CKPT_DIR}"
