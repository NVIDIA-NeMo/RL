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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/runtime_env.sh"

OVERRIDES=(
  "grpo.max_num_steps=${OSWORLD_GRPO_MAX_STEPS:-300}"
  "${OSWORLD_LOGGER_OVERRIDES[@]}"
  "checkpointing.checkpoint_must_save_by=${OSWORLD_CHECKPOINT_MUST_SAVE_BY:-00:03:40:00}"
)
case "${OSWORLD_DISCARD_REPLAY_ON_RESUME:-0}" in
  0) ;;
  # Let SingleController validate the snapshot before regenerating prompts.
  # The recipe can inherit this field from the schema rather than the YAML.
  1) OVERRIDES+=("++checkpointing.load_replay_buffer=false") ;;
  *)
    echo "OSWORLD_DISCARD_REPLAY_ON_RESUME must be 0 or 1" >&2
    exit 2
    ;;
esac

"$SCRIPT_DIR/prepare_gym_agent.sh"
cd "$OSWORLD_RL_ROOT"

if [[ -n "${OSWORLD_SEED:-}" ]]; then
  OVERRIDES+=("grpo.seed=$OSWORLD_SEED")
fi
if [[ -n "${OSWORLD_LR_WARMUP_ITERS:-}" ]]; then
  OVERRIDES+=(
    "policy.megatron_cfg.scheduler.lr_warmup_iters=$OSWORLD_LR_WARMUP_ITERS"
  )
fi
if [[ -n "${OSWORLD_MAX_TOTAL_SEQUENCE_LENGTH:-}" ]]; then
  OVERRIDES+=(
    "policy.max_total_sequence_length=$OSWORLD_MAX_TOTAL_SEQUENCE_LENGTH"
    # NeMo-Gym delegates truncation to the generation engine, so keep its
    # context limit aligned with the policy/packing limit.
    "policy.generation.vllm_cfg.max_model_len=$OSWORLD_MAX_TOTAL_SEQUENCE_LENGTH"
  )
fi
if [[ -n "${OSWORLD_TRAIN_MB_TOKENS:-}" ]]; then
  OVERRIDES+=(
    "policy.sequence_packing.train_mb_tokens=$OSWORLD_TRAIN_MB_TOKENS"
  )
fi
if [[ -n "${OSWORLD_LOGPROB_MB_TOKENS:-}" ]]; then
  OVERRIDES+=(
    "policy.sequence_packing.logprob_mb_tokens=$OSWORLD_LOGPROB_MB_TOKENS"
  )
fi
if [[ -n "${OSWORLD_OPTIMIZER_OFFLOAD_FRACTION:-}" ]]; then
  OVERRIDES+=(
    "policy.megatron_cfg.optimizer.optimizer_offload_fraction=$OSWORLD_OPTIMIZER_OFFLOAD_FRACTION"
  )
fi
if [[ -n "${OSWORLD_PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
  OVERRIDES+=(
    "policy.megatron_cfg.env_vars={PYTORCH_CUDA_ALLOC_CONF: \"$OSWORLD_PYTORCH_CUDA_ALLOC_CONF\"}"
  )
fi
if [[ -n "${OSWORLD_STORAGE_UNIT_PLACEMENT:-}" ]]; then
  placement="$OSWORLD_STORAGE_UNIT_PLACEMENT"
  if [[ "$placement" != all && "$placement" != null ]]; then
    placement="[$placement]"
  fi
  OVERRIDES+=("+data_plane.simple.storage_unit_placement=$placement")
fi
if [[ -n "${OSWORLD_TEMPERATURE:-}" ]]; then
  OVERRIDES+=(
    "policy.generation.temperature=$OSWORLD_TEMPERATURE"
    "policy.generation.val_temperature=$OSWORLD_TEMPERATURE"
  )
fi
if [[ -n "${OSWORLD_MAX_INFLIGHT_PROMPTS:-}" ]]; then
  OVERRIDES+=(
    "async_rl.max_inflight_prompts=$OSWORLD_MAX_INFLIGHT_PROMPTS"
  )
fi
if [[ -n "${OSWORLD_MAX_BUFFERED_ROLLOUTS:-}" ]]; then
  OVERRIDES+=(
    "async_rl.max_buffered_rollouts=$OSWORLD_MAX_BUFFERED_ROLLOUTS"
  )
fi
if [[ -n "${OSWORLD_NUM_PROMPTS_PER_STEP:-}" ]]; then
  OVERRIDES+=(
    "grpo.num_prompts_per_step=$OSWORLD_NUM_PROMPTS_PER_STEP"
  )
fi
if [[ -n "${OSWORLD_MIN_GROUPS_FOR_STREAMING_TRAIN:-}" ]]; then
  OVERRIDES+=(
    "async_rl.min_groups_for_streaming_train=$OSWORLD_MIN_GROUPS_FOR_STREAMING_TRAIN"
  )
fi
if [[ -n "${OSWORLD_NUM_GENERATIONS_PER_PROMPT:-}" ]]; then
  OVERRIDES+=(
    "grpo.num_generations_per_prompt=$OSWORLD_NUM_GENERATIONS_PER_PROMPT"
  )
fi
if [[ -n "${OSWORLD_TRAIN_GLOBAL_BATCH_SIZE:-}" ]]; then
  OVERRIDES+=(
    "policy.train_global_batch_size=$OSWORLD_TRAIN_GLOBAL_BATCH_SIZE"
  )
fi
if [[ -n "${OSWORLD_GENERATION_BATCH_SIZE:-}" ]]; then
  OVERRIDES+=(
    "policy.generation_batch_size=$OSWORLD_GENERATION_BATCH_SIZE"
  )
fi
if [[ -n "${OSWORLD_TRAIN_MAX_PHYSICAL_ROWS_PER_DISPATCH:-}" ]]; then
  OVERRIDES+=(
    "policy.train_max_physical_rows_per_dispatch=$OSWORLD_TRAIN_MAX_PHYSICAL_ROWS_PER_DISPATCH"
  )
fi
if [[ -n "${OSWORLD_LOGPROB_MAX_PHYSICAL_ROWS_PER_DISPATCH:-}" ]]; then
  OVERRIDES+=(
    "policy.logprob_max_physical_rows_per_dispatch=$OSWORLD_LOGPROB_MAX_PHYSICAL_ROWS_PER_DISPATCH"
  )
fi

exec "$OSWORLD_DRIVER_PYTHON" \
  examples/run_single_controller.py \
  --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml \
  "${OVERRIDES[@]}"
