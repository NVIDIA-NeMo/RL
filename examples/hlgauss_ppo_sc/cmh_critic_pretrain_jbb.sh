#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# CMH deployment wrapper. Reuses the established local Slurm/container launcher;
# does not copy/change mounts, caches, NCCL settings or scheduler implementation.
set -euo pipefail
root=/scratch/fsw/portfolios/nemotron/projects/nemotron_sw_post/users/bihu/repos/nano35_ppo
export PROJECT_ROOT="${root}/RL"
export RECIPE=critic_pretrain_jbb.yaml
export NUM_NODES=16 GENERATION_NUM_NODES=0 SEGMENT_SIZE=8
export CHECKPOINT_SAVE_PERIOD=20
export JOB_PREFIX=bihu-nano4329-hlgauss-critic-jbb
export MODEL_PATH=/scratch/fsw/portfolios/nemotron/users/jiaqiz/models/nano-3.5-sft-tugrulv4-step4329
export CRITIC_BACKBONE_CHECKPOINT=/scratch/fsw/portfolios/nemotron/users/jiaqiz/results/jiaqiz-swe-critic-pretrain-subagent-pi0-sftv24swe4329-subagent-gpp32-lr8e-6-gbs1024-priv-rh8a4/step_340/value/weights
# Edit these two paths after adapting the existing Jiaqi rollout shards.
# They are explicit output locations, NOT claims that conversion has completed.
export CRITIC_BANK_DIR="${root}/data/critic_banks/jiaqi_train"
export CRITIC_HELDOUT_BANK_DIR="${root}/data/critic_banks/jiaqi_heldout"
# Required only by the existing launcher's preflight, not by offline training.
export TRAIN_DATA_PATH="${root}/reference_hsg_data/nano4329_swe691_train.jsonl"
export CRITIC_CHECKPOINT=""
unset RAY_LOG_SYNC_FREQUENCY
for bank in "${CRITIC_BANK_DIR}" "${CRITIC_HELDOUT_BANK_DIR}"; do
  if [[ ! -d "${bank}" ]] || [[ -z "$(find "${bank}" -name bank_meta.json -print -quit)" ]]; then
    echo "Missing adapted SingleController bank: ${bank}. Nothing submitted." >&2
    exit 1
  fi
done
[[ -d "${CRITIC_BACKBONE_CHECKPOINT}" ]] || { echo "Missing critic backbone" >&2; exit 1; }
exec bash "${root}/scripts/nano4329_hlgauss_ppo_sc.sh" "$@"
