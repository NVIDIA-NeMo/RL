#!/bin/bash
# Sparse delta-weight refit (vllm_zmq_sparse) smoke for the SingleController
# entrypoint. Step 2's rollouts run on step 1's weights as rebuilt from the
# deltas, so the base smoke's gen_kl_error check fails if a delta is wrong.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)

set -eou pipefail

EXP_NAME=grpo_dp_single_controller_zmq_sparse_refit
RUN_LOG=$SCRIPT_DIR/$EXP_NAME/run.log
JSON_METRICS=$SCRIPT_DIR/$EXP_NAME/metrics.json

EXP_NAME=$EXP_NAME \
    bash "$SCRIPT_DIR/grpo_dp_single_controller.sh" \
    policy.generation.refit_transport=vllm_zmq_sparse \
    ++policy.generation.vllm_cfg.expose_http_server=true \
    ++policy.generation.refit_cfg.sparse.verify_samples_per_payload=16 \
    "$@"

# Present only if the sparse synchronizer ran; a fallback to the collective
# refit logs no refit/ metrics and fails here.
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
cd "$PROJECT_ROOT"
uv run tests/check_metrics.py "$JSON_METRICS" \
    'min(data["refit/transfer/payloads"]) > 0' \
    'min(data["refit/delta/changed_pct"]) > 0' \
    'max(data["refit/delta/changed_pct"]) <= 100' \
    'min(data["refit/delta_verify/samples"]) > 0' \
    'max(data["refit/delta_verify/mismatches"]) == 0'

if ! grep -q "REFIT_ZMQ_GLOBAL_COMMIT" "$RUN_LOG"; then
    echo "[FAIL] sparse refit never committed a transfer (see $RUN_LOG)"
    exit 1
fi
