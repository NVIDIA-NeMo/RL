#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Launch Ergo GRPO (Automodel policy + SGLang BF16 rollouts) on a Slurm cluster of
# 4-GPU GB200 nodes through ray.sub. Submits one self-ending job.
#
#   ACCOUNT=<acct> CONTAINER=<image.sqsh> WORKDIR=<dir> bash tools/ergo/launch_slurm.sh tiny
#   ... launch_slurm.sh tiny      # first 4 layers, 2 nodes, 3 steps (torch dispatcher)
#   ... launch_slurm.sh tiny-hep  # first 4 layers, 2 nodes in one rack: HybridEP, SGLang
#                                 # dummy load, chunked expert refit
#   ... launch_slurm.sh full48    # full model, 48 nodes, EP64 + HybridEP in 16-node rack
#                                 # segments, 6 SGLang TP32/EP32 engines
#   ... launch_slurm.sh full32    # 32 nodes, 4 TP32/EP32 engines; OOMs in training
#   ... launch_slurm.sh full64    # 64 nodes, 16 TP16/EP16 engines; OOMs at first refit
#
# Required: ACCOUNT (Slurm account), CONTAINER (NeMo RL image with the sglang and
# automodel extras), WORKDIR (shared dir for logs, checkpoints and the HF cache).
# Set policy.model_name (tiny*: a view from tools/ergo/make_layer_view.py; full*: the
# Ergo-bf16 checkpoint) through EXTRA_OVERRIDES or edit the recipe; DATA_MOUNTS adds
# container mounts for it.
#
# Optional: PARTITION (batch), QOS_OVERRIDE / TIME_OVERRIDE (per-mode QOS/time limit),
# EXTRA_OVERRIDES='key=value ...' (config overrides), DATA_MOUNTS='src:dst,...',
# NODES_OVERRIDE=N (pair with cluster.num_nodes=N and SGLang num_gpus),
# SEGMENT_OVERRIDE=N (Slurm segment size), SECRETS_FILE (shell file sourced in a
# subshell for WANDB_API_KEY and HF_TOKEN only; never echoed).
set -euo pipefail
MODE=${1:?tiny|tiny-hep|full32|full48|full64}
: "${ACCOUNT:?set ACCOUNT}" "${CONTAINER:?set CONTAINER}" "${WORKDIR:?set WORKDIR}"
PARTITION=${PARTITION:-batch}
RL=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)  # NeMo RL tree: nemo_rl mount, recipes, ray.sub
RECIPES=$RL/examples/configs/recipes/llm
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$WORKDIR/runs/ergo-$MODE-$STAMP
mkdir -p "$OUT"
ENVS="export PYTHONPATH=/opt/nemo-rl:\${PYTHONPATH:-} HF_HOME=$WORKDIR/hf_home HF_DATASETS_CACHE=$WORKDIR/hf_home/datasets"

SEGMENT=""
case $MODE in
  tiny)
    RECIPE=$RECIPES/grpo-ergo-4layer-2n4g-automodel-sglang.yaml
    NODES=2; QOS=interactive; TIME=01:00:00; EXTRA=""
    ;;
  tiny-hep)
    RECIPE=$RECIPES/grpo-ergo-4layer-2n4g-automodel-sglang-hybridep.yaml
    # HybridEP groups must stay inside one NVLink domain.
    NODES=2; QOS=interactive; TIME=01:00:00; SEGMENT=2; EXTRA=""
    ;;
  full32)
    RECIPE=$RECIPES/grpo-ergo-32n4g-gb200-automodel-sglang.yaml
    NODES=32; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true logger.wandb.name=grpo-ergo-32n4g-gb200-automodel-sglang-$STAMP"
    ;;
  full48)
    RECIPE=$RECIPES/grpo-ergo-48n4g-gb200-automodel-sglang.yaml
    NODES=48; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true logger.wandb.name=grpo-ergo-48n4g-gb200-automodel-sglang-$STAMP"
    ;;
  full64)
    RECIPE=$RECIPES/grpo-ergo-64n4g-gb200-automodel-sglang.yaml
    NODES=64; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true logger.wandb.name=grpo-ergo-64n4g-gb200-automodel-sglang-$STAMP"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
QOS=${QOS_OVERRIDE:-$QOS}; TIME=${TIME_OVERRIDE:-$TIME}
NODES=${NODES_OVERRIDE:-$NODES}; SEGMENT=${SEGMENT_OVERRIDE:-$SEGMENT}
MOUNTS="$WORKDIR:$WORKDIR,$RL/nemo_rl:/opt/nemo-rl/nemo_rl"
[[ -n "${DATA_MOUNTS:-}" ]] && MOUNTS="$MOUNTS,$DATA_MOUNTS"
EXTRA="$EXTRA ${EXTRA_OVERRIDES:-}"  # e.g. EXTRA_OVERRIDES='grpo.max_num_steps=4'

# Only WANDB_API_KEY and HF_TOKEN are taken from SECRETS_FILE (sourced in a subshell). Never echoed.
SECRETS=${SECRETS_FILE:-}
if [[ -n "$SECRETS" && -r "$SECRETS" ]]; then
  [[ -n "${WANDB_API_KEY:-}" ]] || WANDB_API_KEY=$(bash -c "source '$SECRETS' >/dev/null 2>&1; printf '%s' \"\${WANDB_API_KEY:-}\"")
  [[ -n "${HF_TOKEN:-}" ]] || HF_TOKEN=$(bash -c "source '$SECRETS' >/dev/null 2>&1; printf '%s' \"\${HF_TOKEN:-}\"")
fi
[[ -n "${HF_TOKEN:-}" ]] && export HF_TOKEN
if [[ $MODE == full* ]]; then
  [[ -n "${WANDB_API_KEY:-}" ]] || { echo "WANDB_API_KEY is not set (env or SECRETS_FILE)" >&2; exit 1; }
  export WANDB_API_KEY
fi

# SEGMENT asks Slurm for N-node segments inside one NVL72 rack and tells NeMo RL to place
# workers by segment, so a HybridEP group never crosses racks (HybridEP's inter-rack
# RDMA path segfaulted for Inkling 2 Small).
SEGMENT_ARG=""
if [[ -n "$SEGMENT" ]]; then
  SEGMENT_ARG="--segment=$SEGMENT"
  EXTRA="$EXTRA cluster.segment_size=$SEGMENT"
fi
cd "$RL"
CONTAINER=$CONTAINER MOUNTS=$MOUNTS GPUS_PER_NODE=4 BASE_LOG_DIR=$OUT \
COMMAND="$ENVS; cd /opt/nemo-rl && uv run --no-sync python examples/run_grpo.py --config $RECIPE logger.log_dir=$OUT/logs checkpointing.checkpoint_dir=$OUT/ckpt $EXTRA" \
sbatch -A "$ACCOUNT" -p "$PARTITION" -q $QOS -N$NODES --gres=gpu:4 --exclusive -t $TIME $SEGMENT_ARG \
  -J "ergo-$MODE-gb200-sglang" -o "$OUT/slurm-%j.out" ray.sub
echo "logs: $OUT"
