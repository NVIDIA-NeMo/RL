#!/bin/bash
# NIXL checkpoint-engine refit smoke for the SingleController entrypoint.
# SingleController sibling of grpo_nixl_non_colocated.sh.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)

set -eou pipefail

EXP_NAME=grpo_dp_single_controller_nixl_refit
RUN_LOG=$SCRIPT_DIR/$EXP_NAME/run.log
JSON_METRICS=$SCRIPT_DIR/$EXP_NAME/metrics.json

EXP_NAME=$EXP_NAME \
    bash "$SCRIPT_DIR/grpo_dp_single_controller.sh" \
    policy.generation.refit_transport=nixl \
    "$@"

# The legacy test's check, on top of the base smoke's stricter ones.
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
cd "$PROJECT_ROOT"
uv run tests/check_metrics.py "$JSON_METRICS" \
    'max(data["train/token_mult_prob_error"]) < 1.05'

# Only the checkpoint-engine synchronizer prints this; without it the run
# fell back to the collective refit and the checks above prove nothing.
if ! grep -q "\[checkpoint engine\] Bucket size:" "$RUN_LOG"; then
    echo "[FAIL] NIXL checkpoint-engine refit was not set up (see $RUN_LOG)"
    exit 1
fi
