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
# Submit a Nemotron 4 Shortcut Lightning GRPO run with Slurm and the repository's ray.sub.
#   IMAGE=<image> MODEL=<checkpoint dir> ACCOUNT=<account> [PARTITION=.. QOS=.. TIME=..] \
#     tools/nemotron4/launch_slurm.sh <proxy|full|super> <max_steps> <run_name> [hydra overrides...]
# proxy: 3 nodes, the 12-layer proxy recipe; MODEL is the proxy directory from make_layer_proxy.py.
# full:  5 nodes in one NVL72 rack segment, the Lightning recipe; MODEL is the Lightning checkpoint.
# super: 18 nodes, one whole NVL72 rack (16 training, 2 generation), the Super recipe; MODEL is the Super checkpoint.
# Launching again with the same run_name resumes from the latest checkpoint in RUN_ROOT/checkpoints/<run_name>
# (checkpointing is on in the full recipe; for the proxy add checkpointing.enabled=true).
set -euo pipefail
MODE=${1:?mode: proxy or full}; STEPS=${2:?max steps}; NAME=${3:?run name}; shift 3
: "${IMAGE:?path of the container image}" "${MODEL:?checkpoint or proxy directory}" "${ACCOUNT:?Slurm account}"
RL_DIR=${RL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
RUN_ROOT=${RUN_ROOT:-$PWD/runs}
PARTITION=${PARTITION:-batch}; TIME=${TIME:-04:00:00}
RECIPES=examples/configs/recipes/llm
case $MODE in
  proxy) RECIPE=$RECIPES/grpo-nemotron4-lightning-proxy-3n4g-automodel-ep8-single-controller-smoke.yaml; NODES=3; SEGMENT="" ;;
  full)  RECIPE=$RECIPES/grpo-nemotron4-lightning-5n4g-automodel-ep16-vllm-r3-single-controller.yaml; NODES=5; SEGMENT="--segment=5" ;;
  super) RECIPE=$RECIPES/grpo-nemotron4-super-18n4g-automodel-ep64-vllm-r3-single-controller.yaml; NODES=18; SEGMENT="--segment=18" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
OUT=$RUN_ROOT/$NAME; CKPT=$RUN_ROOT/checkpoints/$NAME
mkdir -p "$OUT" "$CKPT"
# NRL_IGNORE_VERSION_MISMATCH: the layered environments intentionally differ from the versions NeMo RL pins.
# HF_HOME holds the dataset cache; give it a path that every node can read.
ENVS="export PYTHONPATH=/opt/nemo-rl:\${PYTHONPATH:-} NRL_IGNORE_VERSION_MISMATCH=1 ${HF_HOME:+HF_HOME=$HF_HOME HF_DATASETS_CACHE=$HF_HOME/datasets}"
# The branch's nemo_rl and examples are mounted over the image's copies; the image holds the dependencies.
# ray.sub sets the container working directory to the submit directory, so the checkout itself must be mounted.
MOUNTS="${EXTRA_MOUNTS:+$EXTRA_MOUNTS,}$RL_DIR:$RL_DIR,$RL_DIR/nemo_rl:/opt/nemo-rl/nemo_rl,$RL_DIR/examples:/opt/nemo-rl/examples,$(dirname "$MODEL"):$(dirname "$MODEL"),$RUN_ROOT:$RUN_ROOT${HF_HOME:+,$HF_HOME:$HF_HOME}"
cd "$RL_DIR"
CONTAINER=$IMAGE MOUNTS=$MOUNTS GPUS_PER_NODE=4 BASE_LOG_DIR=$OUT \
COMMAND="$ENVS; cd /opt/nemo-rl && uv run --no-sync python examples/run_single_controller.py --config $RECIPE policy.model_name=$MODEL logger.log_dir=$OUT/logs checkpointing.checkpoint_dir=$CKPT grpo.max_num_steps=$STEPS $*" \
sbatch -A "$ACCOUNT" -p "$PARTITION" ${QOS:+-q "$QOS"} -N"$NODES" $SEGMENT --gres=gpu:4 --exclusive -t "$TIME" -J "nemotron4-$MODE" -o "$OUT/slurm-%j.out" ray.sub
echo "run: $NAME  mode: $MODE  logs: $OUT"
