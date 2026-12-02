#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Driver inside an allocation/container, not a Slurm submitter.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${repo_dir}"
if [[ -n "${ENV_FILE:-}" ]]; then
  source "${ENV_FILE}"
fi
unset RAY_LOG_SYNC_FREQUENCY
: "${MODEL_PATH:?Set MODEL_PATH to Nano4329 HF config/tokenizer}"
: "${CRITIC_BACKBONE_CHECKPOINT:?Set CRITIC_BACKBONE_CHECKPOINT to step_340/value/weights}"
: "${CRITIC_BANK_DIR:?Set CRITIC_BANK_DIR to an adapted SingleController bank}"
: "${CRITIC_HELDOUT_BANK_DIR:?Set CRITIC_HELDOUT_BANK_DIR to the disjoint held-out bank}"
for path in "${CRITIC_BACKBONE_CHECKPOINT}" "${CRITIC_BANK_DIR}" "${CRITIC_HELDOUT_BANK_DIR}"; do
  [[ -d "${path}" ]] || { echo "Missing directory: ${path}" >&2; exit 1; }
done
# Do not silently accept legacy shard_*/group_*.pt as a converted bank.
for bank in "${CRITIC_BANK_DIR}" "${CRITIC_HELDOUT_BANK_DIR}"; do
  if [[ -z "$(find "${bank}" -name bank_meta.json -print -quit)" ]]; then
    echo "Not a SingleController bank (missing bank_meta.json): ${bank}; adapt legacy shards first." >&2
    exit 1
  fi
done
exec uv run examples/run_critic_pretrain_single_controller.py \
  --config examples/hlgauss_ppo_sc/critic_pretrain_jbb.yaml \
  "policy.model_name=${MODEL_PATH}" \
  "value.backbone_checkpoint=${CRITIC_BACKBONE_CHECKPOINT}" \
  "critic_pretrain.bank_dirs=[${CRITIC_BANK_DIR}]" \
  "critic_pretrain.heldout_bank_dirs=[${CRITIC_HELDOUT_BANK_DIR}]" \
  "$@"
