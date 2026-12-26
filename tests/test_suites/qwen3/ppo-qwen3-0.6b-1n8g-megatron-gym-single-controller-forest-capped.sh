#!/bin/bash
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=1
GPUS_PER_NODE=8
STEPS_PER_RUN=8
MAX_STEPS=8
NUM_RUNS=1
NUM_MINUTES=60
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "${PROJECT_ROOT}/3rdparty/Gym-workspace/Gym"
if [[ ! -f env.yaml ]]; then
    printf 'hf_token: %s\n' "${HF_TOKEN:?HF_TOKEN is not set}" > env.yaml
fi
uv run ng_prepare_data "+config_paths=[resources_servers/workplace_assistant/configs/workplace_assistant.yaml]" \
    +output_dirpath=data/workplace_assistant \
    +mode=train_preparation +should_download=true +data_source=huggingface
DATA_DIR="${EXP_DIR}/data"
mkdir -p "${DATA_DIR}"
DATA_FILTER='del(.task_source) | .agent_ref = {type: "responses_api_agents", name: "browsecomp_agent"}'
jq -c "${DATA_FILTER}" data/workplace_assistant/train.jsonl > "${DATA_DIR}/train.jsonl"
jq -c "${DATA_FILTER}" data/workplace_assistant/validation.jsonl > "${DATA_DIR}/validation.jsonl"
cd "${PROJECT_ROOT}"
uv run examples/run_single_controller.py \
    --config "${CONFIG_PATH}" \
    logger.log_dir="${LOG_DIR}" \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="${EXP_NAME}" \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    data.train.data_path="${DATA_DIR}/train.jsonl" \
    data.validation.data_path="${DATA_DIR}/validation.jsonl" \
    "$@" 2>&1 | tee "${RUN_LOG}"
uv run tests/json_dump_tb_logs.py "${LOG_DIR}" --output_path "${JSON_METRICS}"
uv run tests/check_metrics.py "${JSON_METRICS}" \
    'len(data["train/critic/loss"]) == 8' \
    'len(data["train/loss"]) == 7' \
    'min(data["train/critic/loss"]) >= 0' \
    'max(data["train/critic/loss"]) < 1.5' \
    'max(data["train/token_mult_prob_error"]) < 1.05' \
    'min(data["train/global_valid_seqs"]) == 8' \
    'max(data["train/global_valid_seqs"]) == 8' \
    'max(data["train/finalize/segments_dropped_by_cap"]) > 0'
