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
# Run vllm_check.py across several nodes with Ray, for a checkpoint that does not fit one node (Super: 2 nodes, TP8).
# Run it inside a Slurm allocation of N nodes with 4 GPUs each, one task per node:
#   sbatch -N2 --ntasks-per-node=1 --gres=gpu:4 --exclusive -A <account> -p <partition> --wrap \
#     "IMAGE=<image> MODEL=<checkpoint dir> tools/nemotron4/vllm_check_multinode.sh"
# The tensor parallel size is the total GPU count and expert parallelism is on, as in the generation engines of the recipes.
set -euo pipefail
: "${IMAGE:?path of the container image}" "${MODEL:?checkpoint directory}"
RL_DIR=${RL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
NODES=${SLURM_JOB_NUM_NODES:?run inside a Slurm allocation}
GPUS=$((NODES * 4))
export HEAD_ADDR=$(getent hosts "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)" | awk '{print $1}' | head -1)
export GPUS CHECK_ARGS=${CHECK_ARGS:-} MODEL
srun --export=ALL --ntasks-per-node=1 --container-image="$IMAGE" \
    --container-mounts="$RL_DIR:/work/RL,$(dirname "$MODEL"):$(dirname "$MODEL")" --no-container-mount-home bash -c '
V=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker
export VLLM_USE_RUST_FRONTEND=0 RAY_ADDRESS=$HEAD_ADDR:6379
if [ "$SLURM_NODEID" = "0" ]; then
  $V/bin/ray start --head --node-ip-address=$HEAD_ADDR --port=6379 --num-gpus=4
  for i in $(seq 1 60); do
    n=$($V/bin/python -c "import ray; ray.init(address=\"auto\", logging_level=\"ERROR\"); print(int(ray.cluster_resources().get(\"GPU\", 0)))" 2>/dev/null)
    [ "$n" = "$GPUS" ] && break; sleep 5
  done
  echo "RAY_GPUS $n of $GPUS"
  rc=0
  $V/bin/python /work/RL/tools/nemotron4/vllm_check.py "$MODEL" --tp "$GPUS" --expert-parallel --ray $CHECK_ARGS || rc=$?
  $V/bin/ray stop
  exit $rc
else
  sleep 20
  # The head node stops Ray when the check ends, which ends this worker with a non-zero status.
  $V/bin/ray start --address=$HEAD_ADDR:6379 --num-gpus=4 --block || true
fi'
