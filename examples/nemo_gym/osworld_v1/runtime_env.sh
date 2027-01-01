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

set -euo pipefail

: "${OSWORLD_RUN_ROOT:?}"
: "${OSWORLD_CACHE_ROOT:?}"
: "${OSWORLD_RUNTIME_LIB_DIR:?}"
: "${OSWORLD_CHECKPOINT_DIR:?}"
: "${OSWORLD_DRIVER_VENV:?}"
: "${NANO_OMNI_MODEL_NAME:?}"
: "${NANO_OMNI_CHAT_TEMPLATE:?}"
if [[ -z "${OPENSANDBOX_BASE_URL:-}" && -n "${OPENSANDBOX_DOMAIN:-}" ]]; then
  export OPENSANDBOX_BASE_URL="$OPENSANDBOX_DOMAIN"
fi
: "${OPENSANDBOX_BASE_URL:?}"
if [[ -n "${OSWORLD_EVAL_MODE:-}" ]]; then
  : "${OSWORLD_GRPO_VAL_DATA:?}"
else
  : "${OSWORLD_GRPO_TRAIN_DATA:?}"
fi

export OSWORLD_RL_ROOT=/opt/nemo-rl
export OSWORLD_GYM_ROOT="$OSWORLD_RL_ROOT/3rdparty/Gym-workspace/Gym"
OSWORLD_BRIDGE_ROOT="$OSWORLD_RL_ROOT/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"

export OSWORLD_DRIVER_PYTHON="$OSWORLD_DRIVER_VENV/bin/python"
python_version="$(<"$OSWORLD_RL_ROOT/.python-version")"
managed_python="cpython-$python_version-linux-x86_64-gnu/bin/python3"
OSWORLD_MANAGED_PYTHON_ROOT=""
for candidate_root in \
  /opt/uv/python \
  /root/.local/share/uv/python; do
  if [[ -x "$candidate_root/$managed_python" ]]; then
    OSWORLD_MANAGED_PYTHON_ROOT="$candidate_root"
    break
  fi
done
if [[ -z "${OSWORLD_COMPONENT_PYTHON:-}" ]]; then
  for candidate in \
    "${OSWORLD_MANAGED_PYTHON_ROOT:+$OSWORLD_MANAGED_PYTHON_ROOT/$managed_python}" \
    /opt/nemo_rl_venv/bin/python \
    "$OSWORLD_DRIVER_PYTHON"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      export OSWORLD_COMPONENT_PYTHON="$candidate"
      break
    fi
  done
fi
: "${OSWORLD_COMPONENT_PYTHON:?No container-owned Python runtime found}"

export PATH="$OSWORLD_DRIVER_VENV/bin:$PATH"
# Older site images can use a compatible uv from this directory.
if [[ -n "${OSWORLD_UV_BIN_DIR:-}" ]]; then
  test -x "$OSWORLD_UV_BIN_DIR/uv"
  export PATH="$OSWORLD_UV_BIN_DIR:$PATH"
fi
export PYTHONPATH="$OSWORLD_RL_ROOT:$OSWORLD_GYM_ROOT:$OSWORLD_BRIDGE_ROOT/src:$OSWORLD_BRIDGE_ROOT/3rdparty/Megatron-LM"
unset UV_PYTHON
if [[ -n "$OSWORLD_MANAGED_PYTHON_ROOT" ]]; then
  export UV_PYTHON_INSTALL_DIR="$OSWORLD_MANAGED_PYTHON_ROOT"
  export UV_PYTHON_PREFERENCE=only-managed
else
  unset UV_PYTHON_INSTALL_DIR
  export UV_PYTHON_PREFERENCE=only-system
  export UV_PYTHON_DOWNLOADS=never
fi

mapfile -t runtime_libs < "$SCRIPT_DIR/runtime_libs.txt"
for runtime_lib in "${runtime_libs[@]}"; do
  if [[ ! -r "$OSWORLD_RUNTIME_LIB_DIR/$runtime_lib" ]]; then
    echo "Missing or unreadable runtime library: $OSWORLD_RUNTIME_LIB_DIR/$runtime_lib" >&2
    exit 2
  fi
done
export LD_LIBRARY_PATH="$OSWORLD_RUNTIME_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export NEMO_RL_VENV_DIR=/opt/ray_venvs
export NEMO_GYM_VENV_DIR="${OSWORLD_GYM_VENV_DIR:-$OSWORLD_CACHE_ROOT/gym-venvs}"
export NEMO_GYM_EXTRA_ROOTS="$OSWORLD_GYM_ROOT:$OSWORLD_RL_ROOT"
export NRL_FORCE_REBUILD_VENVS=false
export NEMO_LENS_ENABLED="${NEMO_LENS_ENABLED:-0}"

export NRL_REFIT_BUFFER_MEMORY_RATIO="${NRL_REFIT_BUFFER_MEMORY_RATIO:-0.005}"
export NRL_REFIT_NUM_BUFFERS="${NRL_REFIT_NUM_BUFFERS:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
# The Gym agent prefetches task-specific OSWorld files from Hugging Face before
# the first rollout. Override an offline setting inherited from the container;
# fully cached deployments can opt back in explicitly.
export HF_HUB_OFFLINE="${OSWORLD_HF_HUB_OFFLINE:-0}"

export OPENSANDBOX_API_KEY="${OPENSANDBOX_API_KEY:-}"

# Slurm reuses the segment on requeue. Expand the path after Hydra parses '='.
export OSWORLD_RESULTS_DIR="$OSWORLD_RUN_ROOT/exp_001${SLURM_RESTART_COUNT:+/attempt-$SLURM_RESTART_COUNT}"
export WANDB_MODE="${WANDB_MODE:-offline}"
OVERRIDES=('logger.log_dir=${oc.env:OSWORLD_RESULTS_DIR}')
case "${OSWORLD_WANDB_ENABLED:-}" in
  "") ;;
  true|false) OVERRIDES+=("logger.wandb_enabled=$OSWORLD_WANDB_ENABLED") ;;
  *)
    echo "OSWORLD_WANDB_ENABLED must be true or false" >&2
    exit 2
    ;;
esac

# Preflight and the driver must resolve the same recipe, including CLI overrides.
case "${OSWORLD_EVAL_MODE:-}" in
  "") CONFIG=examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml ;;
  sft|checkpoint)
    if [[ "$OSWORLD_EVAL_MODE" == checkpoint ]]; then
      : "${OSWORLD_EVAL_CHECKPOINT_DIR:?}"
    fi
    CONFIG="${OSWORLD_EVAL_CONFIG:-examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_eval_${OSWORLD_EVAL_MODE}.yaml}"
    ;;
  *)
    echo "OSWORLD_EVAL_MODE must be sft or checkpoint" >&2
    exit 2
    ;;
esac
# Ray workers can start outside the checkout even when the driver runs there.
OVERRIDES+=('policy.generation.vllm_cfg.reasoning_parser_plugin=${oc.env:OSWORLD_RL_ROOT}/nemo_rl/models/generation/vllm/reasoning_parsers/nano_v3_reasoning_parser.py')

export SWANLAB_MODE="${SWANLAB_MODE:-disabled}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${OSWORLD_HF_HOME:-$OSWORLD_CACHE_ROOT/huggingface}"
export XDG_CACHE_HOME="$OSWORLD_CACHE_ROOT/xdg"
export WANDB_DIR="$OSWORLD_RUN_ROOT/wandb"
export WANDB_CACHE_DIR="$OSWORLD_CACHE_ROOT/wandb"
export WANDB_CONFIG_DIR="$OSWORLD_CACHE_ROOT/wandb-config"
export WANDB_DATA_DIR="$OSWORLD_CACHE_ROOT/wandb-data"
export SWANLAB_SAVE_DIR="$OSWORLD_CACHE_ROOT/swanlab"
export TORCHINDUCTOR_CACHE_DIR="$OSWORLD_CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$OSWORLD_CACHE_ROOT/triton"
export CUDA_CACHE_PATH="$OSWORLD_CACHE_ROOT/cuda"
export TORCH_EXTENSIONS_DIR="$OSWORLD_CACHE_ROOT/torch-extensions"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0 10.0}"

mkdir -p \
  "$OSWORLD_RESULTS_DIR" \
  "$OSWORLD_CHECKPOINT_DIR" \
  "$NEMO_GYM_VENV_DIR" \
  "$HF_HOME" \
  "$WANDB_DIR" \
  "$WANDB_CACHE_DIR" \
  "$WANDB_CONFIG_DIR" \
  "$WANDB_DATA_DIR" \
  "$SWANLAB_SAVE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" \
  "$TRITON_CACHE_DIR" \
  "$CUDA_CACHE_PATH" \
  "$TORCH_EXTENSIONS_DIR"

test -x "$OSWORLD_DRIVER_PYTHON"
test -x "$OSWORLD_COMPONENT_PYTHON"
test -r "$NANO_OMNI_MODEL_NAME/config.json"
test -r "$NANO_OMNI_CHAT_TEMPLATE"
if [[ ! -f "$OSWORLD_BRIDGE_ROOT/src/megatron/bridge/__init__.py" ]] \
  || [[ ! -f "$OSWORLD_BRIDGE_ROOT/3rdparty/Megatron-LM/megatron/core/__init__.py" ]]; then
  echo "Megatron-Bridge submodules are unavailable under $OSWORLD_BRIDGE_ROOT" >&2
  exit 2
fi
if [[ -n "${OSWORLD_EVAL_MODE:-}" ]]; then
  test -s "$OSWORLD_GRPO_VAL_DATA"
else
  test -s "$OSWORLD_GRPO_TRAIN_DATA"
fi
