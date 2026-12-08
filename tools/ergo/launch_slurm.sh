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

# Launch Ergo GRPO (Automodel policy + SGLang or vLLM BF16 rollouts) on a Slurm cluster of
# 4-GPU GB200 nodes through ray.sub. Submits one self-ending job.
#
#   ACCOUNT=<acct> CONTAINER=<image.sqsh> WORKDIR=<dir> bash tools/ergo/launch_slurm.sh tiny
#   ... launch_slurm.sh tiny      # first 4 layers, 2 nodes, 3 steps (torch dispatcher)
#   ... launch_slurm.sh tiny-hep  # first 4 layers, 2 nodes in one rack: HybridEP, SGLang
#                                 # dummy load, chunked expert refit
#   ... launch_slurm.sh tiny-vllm-async  # first 4 layers, 3 nodes: async GRPO, Automodel on 2
#                                 # nodes + vLLM TP4/EP4 on 1 (needs a CONTAINER whose vLLM
#                                 # serves Ergo, vllm-project/vllm#71117)
#   ... launch_slurm.sh tiny-vllm-r3  # first 4 layers, 2 nodes: colocated vLLM TP4/EP4 with
#                                 # Router Replay (same CONTAINER requirement)
#   ... launch_slurm.sh full64    # full model, 64 nodes, EP64 + HybridEP in 16-node rack
#                                 # segments, 8 SGLang TP32/EP32 engines
#   ... launch_slurm.sh full64-vllm-r3  # full64 with SGLang swapped for 8 colocated vLLM
#                                 # TP32/EP32 engines and Router Replay
#   ... launch_slurm.sh full80-vllm-async  # full model, async: Automodel EP64 on 64 nodes +
#                                 # 2 vLLM TP32/EP32 engines on 16 (normal QOS: > 64 nodes)
#   ... launch_slurm.sh full32    # 32 nodes, 4 TP32/EP32 engines; OOMs in training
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
# SEGMENT_OVERRIDE=N (Slurm segment size), NODELIST=host,... (sbatch -w),
# EXCLUDE=host,... (sbatch -x), SECRETS_FILE (shell file sourced in a
# subshell for WANDB_API_KEY and HF_TOKEN only; never echoed).
#
# full* modes checkpoint and resume: checkpoints go to a fixed dir
# ($WORKDIR/checkpoints/ergo-<mode>; CKPT_DIR_OVERRIDE changes it) and every job resumes
# from its latest checkpoint. Each job saves SAVE_MARGIN_MIN (default 15) minutes before
# its time limit (or at SAVE_BY_OVERRIDE, DD:HH:MM:SS from job start), then exits.
# CHAIN=N submits N jobs, each starting after the previous one exits cleanly (afterok),
# so a run continues across time limits; a failed job stops the chain. All jobs of a
# checkpoint dir log to one W&B run (id kept in <checkpoint dir>/wandb_run_id).
set -euo pipefail
MODE=${1:?tiny|tiny-hep|tiny-vllm-async|tiny-vllm-r3|full32|full64|full64-vllm-r3|full80-vllm-async}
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
  tiny-vllm-async)
    RECIPE=$RECIPES/grpo-ergo-4layer-3n4g-automodel-vllm-async.yaml
    NODES=3; QOS=interactive; TIME=01:00:00; EXTRA=""
    ;;
  tiny-vllm-r3)
    RECIPE=$RECIPES/grpo-ergo-4layer-2n4g-automodel-vllm-r3.yaml
    NODES=2; QOS=interactive; TIME=01:00:00; EXTRA=""
    ;;
  full32)
    RECIPE=$RECIPES/grpo-ergo-32n4g-gb200-automodel-sglang.yaml
    NODES=32; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true"
    ;;
  full80-vllm-async)
    RECIPE=$RECIPES/grpo-ergo-80n4g-gb200-automodel-vllm-async.yaml
    # HybridEP: each EP64 group inside one 16-node rack segment.
    NODES=80; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true"
    ;;
  full64)
    RECIPE=$RECIPES/grpo-ergo-64n4g-gb200-automodel-sglang.yaml
    NODES=64; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true"
    ;;
  full64-vllm-r3)
    RECIPE=$RECIPES/grpo-ergo-64n4g-gb200-automodel-vllm-r3.yaml
    NODES=64; QOS=normal; TIME=04:00:00; SEGMENT=16
    EXTRA="logger.wandb_enabled=true"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
QOS=${QOS_OVERRIDE:-$QOS}; TIME=${TIME_OVERRIDE:-$TIME}
NODES=${NODES_OVERRIDE:-$NODES}; SEGMENT=${SEGMENT_OVERRIDE:-$SEGMENT}
MOUNTS="$WORKDIR:$WORKDIR,$RL/nemo_rl:/opt/nemo-rl/nemo_rl"
[[ -n "${DATA_MOUNTS:-}" ]] && MOUNTS="$MOUNTS,$DATA_MOUNTS"

CHAIN=${CHAIN:-1}
if [[ $MODE == full* ]]; then
  CKPT_DIR=${CKPT_DIR_OVERRIDE:-$WORKDIR/checkpoints/ergo-$MODE}
  mkdir -p "$CKPT_DIR"
  # checkpoint_must_save_by (DD:HH:MM:SS from job start) = time limit - SAVE_MARGIN_MIN.
  # Slurm time is [D-]HH:MM:SS. The margin covers one step, the ~13 TB save and teardown.
  SAVE_MARGIN_MIN=${SAVE_MARGIN_MIN:-15}
  t=$TIME; days=0
  if [[ $t == *-* ]]; then days=${t%%-*}; t=${t#*-}; fi
  IFS=: read -r hh mm ss <<<"$t"
  save_by=$(( ((10#$days*24 + 10#$hh)*60 + 10#$mm)*60 + 10#${ss:-0} - SAVE_MARGIN_MIN*60 ))
  (( save_by > 0 )) || { echo "TIME=$TIME is shorter than SAVE_MARGIN_MIN=$SAVE_MARGIN_MIN" >&2; exit 2; }
  SAVE_BY=$(printf '%02d:%02d:%02d:%02d' $((save_by/86400)) $((save_by%86400/3600)) $((save_by%3600/60)) $((save_by%60)))
  SAVE_BY=${SAVE_BY_OVERRIDE:-$SAVE_BY}
  # One W&B run per checkpoint dir: resumed jobs append to it.
  [[ -s $CKPT_DIR/wandb_run_id ]] || echo "ergo-$MODE-$STAMP" >"$CKPT_DIR/wandb_run_id"
  WANDB_ID=$(cat "$CKPT_DIR/wandb_run_id")
  EXTRA="$EXTRA checkpointing.checkpoint_must_save_by=$SAVE_BY logger.wandb.id=$WANDB_ID logger.wandb.resume=allow logger.wandb.name=grpo-$WANDB_ID"
  echo "checkpoint_dir=$CKPT_DIR  must_save_by=$SAVE_BY (limit $TIME)  wandb id=$WANDB_ID  chain=$CHAIN"
else
  CKPT_DIR=$OUT/ckpt
  (( CHAIN == 1 )) || { echo "CHAIN needs a full* mode" >&2; exit 2; }
fi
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
DEP=""
for ((i = 1; i <= CHAIN; i++)); do
  JOB=$(CONTAINER=$CONTAINER MOUNTS=$MOUNTS GPUS_PER_NODE=4 BASE_LOG_DIR=$OUT \
    COMMAND="$ENVS; cd /opt/nemo-rl && uv run --no-sync python examples/run_grpo.py --config $RECIPE logger.log_dir=$OUT/logs checkpointing.checkpoint_dir=$CKPT_DIR $EXTRA" \
    sbatch --parsable $DEP -A "$ACCOUNT" -p "$PARTITION" -q $QOS -N$NODES --gres=gpu:4 --exclusive -t $TIME $SEGMENT_ARG ${NODELIST:+-w "$NODELIST"} ${EXCLUDE:+-x "$EXCLUDE"} \
      -J "ergo-$MODE-gb200-sglang" -o "$OUT/slurm-%j.out" ray.sub)
  JOB=${JOB%%;*}  # --parsable prints "id[;cluster]"
  echo "submitted job $JOB ($i/$CHAIN)"
  DEP="--dependency=afterok:$JOB"
done
echo "logs: $OUT"
