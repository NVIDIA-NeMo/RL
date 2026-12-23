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
RL_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd -P)"
RAY_SUB="$RL_ROOT/ray.sub"

usage() {
  cat <<EOF
Usage: $0 [ENV_FILE]

ENV_FILE defaults to $SCRIPT_DIR/.env. Start from env.example and keep the
result outside git because it contains the OpenSandbox API key.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if (( $# > 1 )); then
  usage >&2
  exit 2
fi

ENV_FILE="${1:-$SCRIPT_DIR/.env}"
if [[ ! -r "$ENV_FILE" ]]; then
  echo "Environment file is not readable: $ENV_FILE" >&2
  usage >&2
  exit 2
fi

set -a
source "$ENV_FILE"
set +a
if [[ -n "${OSWORLD_GRPO_VAL_DATA_OVERRIDE:-}" ]]; then
  export OSWORLD_GRPO_VAL_DATA="$OSWORLD_GRPO_VAL_DATA_OVERRIDE"
fi

OSWORLD_DRIVER_SCRIPT="${OSWORLD_DRIVER_SCRIPT:-driver.sh}"
OSWORLD_JOB_NAME="${OSWORLD_JOB_NAME:-osw-v1-b8k8}"
case "$OSWORLD_DRIVER_SCRIPT" in
  driver.sh)
    # The fixed training recipe reserves one policy and three generation nodes.
    required_gpu_nodes=4
    unset OSWORLD_EVAL_MODE
    ;;
  eval_driver.sh)
    required_gpu_nodes=1
    # ray.sub requests singleton by job name; independent shards must not queue behind each other.
    OSWORLD_JOB_NAME+="-$(< /proc/sys/kernel/random/uuid)"
    ;;
  *)
    echo "Unsupported OSWORLD_DRIVER_SCRIPT: $OSWORLD_DRIVER_SCRIPT" >&2
    exit 2
    ;;
esac
OSWORLD_NUM_NODES="${OSWORLD_NUM_NODES:-$required_gpu_nodes}"

if [[ -z "${OPENSANDBOX_BASE_URL:-}" && -n "${OPENSANDBOX_DOMAIN:-}" ]]; then
  export OPENSANDBOX_BASE_URL="$OPENSANDBOX_DOMAIN"
fi
export OPENSANDBOX_API_KEY="${OPENSANDBOX_API_KEY:-}"

required_vars=(
  CONTAINER
  OSWORLD_CONTAINER_SHA256
  NANO_OMNI_MODEL_NAME
  NANO_OMNI_CHAT_TEMPLATE
  OPENSANDBOX_BASE_URL
  SLURM_ACCOUNT
  SLURM_PARTITION
  OSWORLD_RESULTS_ROOT
)
if [[ "$OSWORLD_DRIVER_SCRIPT" == "eval_driver.sh" ]]; then
  case "${OSWORLD_EVAL_MODE:-}" in
    sft|checkpoint) ;;
    *)
      echo "OSWORLD_EVAL_MODE must be sft or checkpoint" >&2
      exit 2
      ;;
  esac
  required_vars+=(OSWORLD_EVAL_MODE OSWORLD_GRPO_VAL_DATA)
  if [[ "${OSWORLD_EVAL_MODE:-}" == "checkpoint" ]]; then
    required_vars+=(OSWORLD_EVAL_CHECKPOINT_DIR)
  fi
else
  required_vars+=(OSWORLD_GRPO_TRAIN_DATA)
fi
for name in "${required_vars[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "Required variable is unset: $name" >&2
    exit 2
  fi
done

canonical_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Required file does not exist: $path" >&2
    exit 2
  fi
  readlink -f "$path"
}

canonical_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "Required directory does not exist: $path" >&2
    exit 2
  fi
  readlink -f "$path"
}

export CONTAINER
CONTAINER="$(canonical_file "$CONTAINER")"
if [[ ! -s "$CONTAINER" || "$CONTAINER" == *[[:space:]]* ]]; then
  echo "CONTAINER must be a nonempty image with no whitespace in its path: $CONTAINER" >&2
  exit 2
fi
if [[ ! "$OSWORLD_CONTAINER_SHA256" =~ ^[[:xdigit:]]{64}$ ]]; then
  echo "OSWORLD_CONTAINER_SHA256 must be the SHA-256 of the staged .sqsh (64 hex characters)" >&2
  exit 2
fi
export NANO_OMNI_MODEL_NAME
NANO_OMNI_MODEL_NAME="$(canonical_dir "$NANO_OMNI_MODEL_NAME")"
export NANO_OMNI_CHAT_TEMPLATE
NANO_OMNI_CHAT_TEMPLATE="$(canonical_file "$NANO_OMNI_CHAT_TEMPLATE")"
if [[ "$OSWORLD_DRIVER_SCRIPT" != "eval_driver.sh" ]]; then
  export OSWORLD_GRPO_TRAIN_DATA
  OSWORLD_GRPO_TRAIN_DATA="$(canonical_file "$OSWORLD_GRPO_TRAIN_DATA")"
fi
if [[ "$OSWORLD_DRIVER_SCRIPT" == "eval_driver.sh" ]]; then
  export OSWORLD_GRPO_VAL_DATA
  OSWORLD_GRPO_VAL_DATA="$(canonical_file "$OSWORLD_GRPO_VAL_DATA")"
fi
if [[ "$OSWORLD_DRIVER_SCRIPT" == "eval_driver.sh" && "${OSWORLD_EVAL_MODE:-}" == "checkpoint" ]]; then
  export OSWORLD_EVAL_CHECKPOINT_DIR
  OSWORLD_EVAL_CHECKPOINT_DIR="$(canonical_dir "$OSWORLD_EVAL_CHECKPOINT_DIR")"
fi

test -r "$NANO_OMNI_MODEL_NAME/config.json"
if [[ "$OSWORLD_DRIVER_SCRIPT" != "eval_driver.sh" ]]; then
  test -s "$OSWORLD_GRPO_TRAIN_DATA"
fi
test -r "$RAY_SUB"
MEGATRON_BRIDGE_ROOT="$RL_ROOT/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
if [[ ! -f "$MEGATRON_BRIDGE_ROOT/src/megatron/bridge/__init__.py" ]] \
  || [[ ! -f "$MEGATRON_BRIDGE_ROOT/3rdparty/Megatron-LM/megatron/core/__init__.py" ]]; then
  echo "Megatron-Bridge submodules are not initialized." >&2
  echo "Run: git submodule update --init --recursive 3rdparty/Megatron-Bridge-workspace/Megatron-Bridge" >&2
  exit 2
fi

OSWORLD_CHAIN_LENGTH="${OSWORLD_CHAIN_LENGTH:-1}"
OSWORLD_GRPO_MAX_STEPS="${OSWORLD_GRPO_MAX_STEPS:-300}"
if ! [[ "$OSWORLD_CHAIN_LENGTH" =~ ^[1-9][0-9]*$ ]]; then
  echo "OSWORLD_CHAIN_LENGTH must be a positive integer" >&2
  exit 2
fi
if ! [[ "$OSWORLD_GRPO_MAX_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "OSWORLD_GRPO_MAX_STEPS must be a positive integer" >&2
  exit 2
fi
if ! [[ "$OSWORLD_NUM_NODES" =~ ^[1-9][0-9]*$ ]]; then
  echo "OSWORLD_NUM_NODES must be a positive integer" >&2
  exit 2
fi
dedicated_head="${DEDICATED_RAY_HEAD:-0}"
if [[ "$dedicated_head" != 0 && "$dedicated_head" != 1 ]]; then
  echo "DEDICATED_RAY_HEAD must be 0 or 1" >&2
  exit 2
fi
if (( OSWORLD_NUM_NODES - dedicated_head < required_gpu_nodes )); then
  echo "$OSWORLD_DRIVER_SCRIPT requires at least $required_gpu_nodes GPU nodes (OSWORLD_NUM_NODES=$OSWORLD_NUM_NODES, DEDICATED_RAY_HEAD=$dedicated_head)" >&2
  exit 2
fi
export OSWORLD_CHAIN_LENGTH OSWORLD_GRPO_MAX_STEPS

OSWORLD_CHAIN_DEPENDENCY="${OSWORLD_CHAIN_DEPENDENCY:-afterok}"
case "$OSWORLD_CHAIN_DEPENDENCY" in
  afterok|afterany) ;;
  *)
    echo "OSWORLD_CHAIN_DEPENDENCY must be afterok or afterany" >&2
    exit 2
    ;;
esac
previous_job="${OSWORLD_CHAIN_AFTER_JOB:-}"
if [[ -n "$previous_job" && ! "$previous_job" =~ ^[1-9][0-9]*$ ]]; then
  echo "OSWORLD_CHAIN_AFTER_JOB must be a Slurm job ID" >&2
  exit 2
fi

# Pin the exact shared file used by both launchers, not the registry manifest.
actual_container_sha256="$(sha256sum < "$CONTAINER" | awk '{print $1}')"
if [[ "$actual_container_sha256" != "${OSWORLD_CONTAINER_SHA256,,}" ]]; then
  echo "Container checksum mismatch: $CONTAINER" >&2
  echo "expected: $OSWORLD_CONTAINER_SHA256" >&2
  echo "actual:   $actual_container_sha256" >&2
  exit 2
fi

mkdir -p "$OSWORLD_RESULTS_ROOT"
OSWORLD_RESULTS_ROOT="$(readlink -f "$OSWORLD_RESULTS_ROOT")"
export OSWORLD_RESULTS_ROOT

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_name="${OSWORLD_RUN_NAME:-${OSWORLD_RUN_PREFIX:-osworld-v1-cc-b8k8}-$timestamp}"
if [[ "$run_name" == */* ]]; then
  echo "OSWORLD_RUN_NAME must not contain '/': $run_name" >&2
  exit 2
fi
series_root="${OSWORLD_SERIES_ROOT:-$OSWORLD_RESULTS_ROOT/$run_name}"
if [[ "$OSWORLD_DRIVER_SCRIPT" == eval_driver.sh && -z "${OSWORLD_SERIES_ROOT:-}" && -z "${OSWORLD_RUN_NAME:-}" ]]; then
  # Independent eval shards can start in the same second.
  series_root="$(mktemp -d "$series_root.XXXXXXXX")"
fi
mkdir -p "$series_root/segments"
series_root="$(readlink -f "$series_root")"
export OSWORLD_SERIES_ROOT="$series_root"

checkpoint_dir="${OSWORLD_CHECKPOINT_DIR:-$series_root/checkpoints}"
cache_root="${OSWORLD_CACHE_ROOT:-$OSWORLD_RESULTS_ROOT/.cache}"
runtime_lib_dir="${OSWORLD_RUNTIME_LIB_DIR:-$cache_root/runtime-libs}"
gym_venv_dir="${OSWORLD_GYM_VENV_DIR:-$cache_root/gym-venvs}"
mkdir -p "$checkpoint_dir" "$cache_root" "$runtime_lib_dir" "$gym_venv_dir"
export OSWORLD_CHECKPOINT_DIR="$(readlink -f "$checkpoint_dir")"
export OSWORLD_CACHE_ROOT="$(readlink -f "$cache_root")"
export OSWORLD_RUNTIME_LIB_DIR="$(readlink -f "$runtime_lib_dir")"
export OSWORLD_GYM_VENV_DIR="$(readlink -f "$gym_venv_dir")"

copy_runtime_lib() {
  local library="$1"
  local destination="$OSWORLD_RUNTIME_LIB_DIR/$library"
  local source=""
  local ldconfig_bin=""
  if [[ -r "$destination" ]]; then
    return
  fi
  if command -v ldconfig >/dev/null 2>&1; then
    ldconfig_bin="$(command -v ldconfig)"
  elif [[ -x /sbin/ldconfig ]]; then
    ldconfig_bin=/sbin/ldconfig
  fi
  if [[ -n "$ldconfig_bin" ]]; then
    source="$("$ldconfig_bin" -p 2>/dev/null | awk -v lib="$library" '$1 == lib && $NF ~ /^\// && !found {print $NF; found=1}')"
  fi
  if [[ -z "$source" || ! -r "$source" ]]; then
    for candidate in \
      "/lib/x86_64-linux-gnu/$library" \
      "/usr/lib/x86_64-linux-gnu/$library"; do
      if [[ -r "$candidate" ]]; then
        source="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$source" || ! -r "$source" ]]; then
    echo "Cannot locate $library; set OSWORLD_RUNTIME_LIB_DIR to a prepared directory" >&2
    exit 2
  fi
  # Concurrent submissions must not cache a partial copy as a readable library.
  local staged
  staged="$(mktemp -- "$destination.partial.XXXXXXXX")"
  if ! cp -L --preserve=mode -- "$source" "$staged" || ! mv -fT -- "$staged" "$destination"; then
    rm -f -- "$staged"
    exit 2
  fi
}

for library in libopenblas.so.0 libgfortran.so.5 libquadmath.so.0 libgcc_s.so.1; do
  copy_runtime_lib "$library"
done

for script in \
  "$RAY_SUB" \
  "$SCRIPT_DIR/runtime_env.sh" \
  "$SCRIPT_DIR/node_setup.sh" \
  "$SCRIPT_DIR/prepare_gym_agent.sh" \
  "$SCRIPT_DIR/$OSWORLD_DRIVER_SCRIPT"; do
  bash -n "$script"
done

validate_mount_path() {
  if [[ "$1" == *[,:[:space:]]* ]]; then
    echo "Pyxis mount paths cannot contain commas, colons, or whitespace: $1" >&2
    exit 2
  fi
}

validate_mount_path "$RL_ROOT"
declare -A identity_mounts=()
mount_specs=("$RL_ROOT:/opt/nemo-rl")
add_identity_mount() {
  local path="$1"
  local mounted_path
  if [[ ! -d "$path" ]]; then
    path="$(dirname "$path")"
  fi
  path="$(readlink -f "$path")"
  validate_mount_path "$path"
  for mounted_path in "${!identity_mounts[@]}"; do
    if [[ "$path" == "$mounted_path" || "$path" == "$mounted_path/"* ]]; then
      return
    fi
  done
  if [[ -z "${identity_mounts[$path]+set}" ]]; then
    identity_mounts["$path"]=1
    mount_specs+=("$path:$path")
  fi
}

add_identity_mount "$NANO_OMNI_MODEL_NAME"
add_identity_mount "$NANO_OMNI_CHAT_TEMPLATE"
if [[ "$OSWORLD_DRIVER_SCRIPT" != "eval_driver.sh" ]]; then
  add_identity_mount "$OSWORLD_GRPO_TRAIN_DATA"
fi
if [[ "$OSWORLD_DRIVER_SCRIPT" == "eval_driver.sh" ]]; then
  add_identity_mount "$OSWORLD_GRPO_VAL_DATA"
fi
if [[ "$OSWORLD_DRIVER_SCRIPT" == "eval_driver.sh" && "${OSWORLD_EVAL_MODE:-}" == "checkpoint" ]]; then
  add_identity_mount "$OSWORLD_EVAL_CHECKPOINT_DIR"
fi
add_identity_mount "$OSWORLD_RESULTS_ROOT"
add_identity_mount "$OSWORLD_SERIES_ROOT"
add_identity_mount "$OSWORLD_CHECKPOINT_DIR"
add_identity_mount "$OSWORLD_CACHE_ROOT"
add_identity_mount "$OSWORLD_RUNTIME_LIB_DIR"
add_identity_mount "$OSWORLD_GYM_VENV_DIR"
if [[ -n "${OSWORLD_UV_BIN_DIR:-}" ]]; then
  export OSWORLD_UV_BIN_DIR="$(readlink -f "$OSWORLD_UV_BIN_DIR")"
  add_identity_mount "$OSWORLD_UV_BIN_DIR"
fi
if [[ -n "${OSWORLD_HF_HOME:-}" ]]; then
  mkdir -p "$OSWORLD_HF_HOME"
  export OSWORLD_HF_HOME="$(readlink -f "$OSWORLD_HF_HOME")"
  add_identity_mount "$OSWORLD_HF_HOME"
fi

export MOUNTS
MOUNTS="$(IFS=,; echo "${mount_specs[*]}")"
export GPUS_PER_NODE=8
export NUM_NODES="$OSWORLD_NUM_NODES"
export OSWORLD_EXECUTION_ROOT=/opt/nemo-rl/examples/nemo_gym/osworld_v1
export OSWORLD_DRIVER_VENV="${OSWORLD_DRIVER_VENV:-/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker}"
export CC_RAY_BIN="$OSWORLD_DRIVER_VENV/bin/ray"
export RAY_STRICT_SETUP=1
export CONTAINER_WORKDIR="${OSWORLD_CONTAINER_WORKDIR:-/opt/nemo-rl}"
export SETUP_COMMAND="bash '$OSWORLD_EXECUTION_ROOT/node_setup.sh'"
export COMMAND="bash '$OSWORLD_EXECUTION_ROOT/$OSWORLD_DRIVER_SCRIPT'"
export OSWORLD_POOL_REF="${OSWORLD_POOL_REF:-osworld-kvm}"
export OSWORLD_MAX_STEPS="${OSWORLD_MAX_STEPS:-150}"
export OSWORLD_MAX_PARALLEL_ROLLOUTS="${OSWORLD_MAX_PARALLEL_ROLLOUTS:-8}"
export OSWORLD_CHECKPOINT_MUST_SAVE_BY="${OSWORLD_CHECKPOINT_MUST_SAVE_BY:-00:03:40:00}"
export OSWORLD_SEED="${OSWORLD_SEED:-42}"

exclude_args=()
if [[ -n "${OSWORLD_EXCLUDE_NODES:-}" ]]; then
  exclude_args+=(--exclude="$OSWORLD_EXCLUDE_NODES")
fi
gres_args=()
if [[ -n "${OSWORLD_SBATCH_GRES-gpu:8}" ]]; then
  gres_args+=(--gres="${OSWORLD_SBATCH_GRES-gpu:8}")
fi
comment_args=()
if [[ -n "${OSWORLD_REAPER_COMMENT:-}" ]]; then
  comment_args+=(--comment="$OSWORLD_REAPER_COMMENT")
fi

if [[ "${OSWORLD_SUBMIT_DRY_RUN:-0}" == "1" ]]; then
  printf 'container=%s\ncontainer_sha256=%s\n' "$CONTAINER" "$actual_container_sha256"
  printf 'dry_run=ok\nseries_root=%s\ncheckpoint_dir=%s\nmounts=%s\n' \
    "$series_root" "$OSWORLD_CHECKPOINT_DIR" "$MOUNTS"
  exit 0
fi

# Keep the locks through sbatch and recording its job ID. Two different series
# can also point at the same checkpoint directory; eval jobs are read-only.
submission_manifest="$series_root/submissions.tsv"
exec {manifest_fd}>>"$submission_manifest"
flock "$manifest_fd"
if [[ ! -s "$submission_manifest" ]]; then
  printf 'segment\tjob_id\tdependency\tlog_dir\tcheckpoint_writer_dir\n' >&"$manifest_fd"
fi

writer_dir=-
if [[ "$OSWORLD_DRIVER_SCRIPT" == driver.sh ]]; then
  writer_dir="$OSWORLD_CHECKPOINT_DIR"
  writers="$writer_dir/.osworld-writers"
  exec {writer_fd}>>"$writers"
  flock "$writer_fd"
  if [[ ! -s "$writers" ]]; then
    # Untyped legacy rows could be writers. New rows identify the directory or '-' for eval.
    awk -F '\t' 'NR > 1 && (NF < 5 || $5 == ENVIRON["OSWORLD_CHECKPOINT_DIR"]) {print $2}' \
      "$submission_manifest" >&"$writer_fd"
  fi
  mapfile -t jobs < "$writers"
  if (( ${#jobs[@]} )); then
    job_ids="$(IFS=,; echo "${jobs[*]}")"
    if ! [[ "$job_ids" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
      echo "Invalid Slurm job IDs in $writers" >&2
      exit 2
    fi
    if ! states="$(squeue -h -j "$job_ids" -t all -o '%i %T' 2>&1)"; then
      # Slurm reports a purged single job as invalid rather than an empty list.
      if [[ "$job_ids" != *,* && "$states" == *"Invalid job id specified"* ]]; then
        states=""
      else
        echo "Cannot determine checkpoint writer status: $states" >&2
        exit 2
      fi
    fi
    declare -A active=()
    while read -r job state; do
      [[ -n "$job" ]] || continue
      if [[ ! "$job" =~ ^[0-9]+$ || -z "$state" ]]; then
        echo "Unexpected squeue response: $job $state" >&2
        exit 2
      fi
      case "$state" in
        BOOT_FAIL|CANCELLED|COMPLETED|DEADLINE|FAILED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|TIMEOUT) ;;
        *) active[$job]="$state" ;;
      esac
    done <<< "$states"
    # A cancelled chain tail does not mean all its predecessors have stopped.
    for ((i = ${#jobs[@]} - 1; i >= 0; i--)); do
      job="${jobs[i]}"
      [[ -n "${active[$job]:-}" ]] || continue
      if [[ "$previous_job" != "$job" ]]; then
        echo "Checkpoint writer $job is ${active[$job]}; wait or set OSWORLD_CHAIN_AFTER_JOB=$job" >&2
        exit 2
      fi
      unset 'active[$job]'
      for other in "${!active[@]}"; do
        previous_job+=":$other"
      done
      break
    done
  fi
fi

next_segment=1
for ((offset = 0; offset < OSWORLD_CHAIN_LENGTH; offset++)); do
  while true; do
    printf -v segment_name 'segment-%03d' "$next_segment"
    segment_root="$series_root/segments/$segment_name"
    next_segment=$((next_segment + 1))
    if mkdir "$segment_root" 2>/dev/null; then
      break
    fi
    if [[ ! -d "$segment_root" ]]; then
      echo "Cannot reserve segment: $segment_root" >&2
      exit 2
    fi
  done
  export OSWORLD_RUN_ROOT="$segment_root"
  export OSWORLD_RESULTS_DIR="$segment_root/exp_001"
  export BASE_LOG_DIR="$segment_root"

  dependency_args=()
  dependency_label=""
  if [[ -n "$previous_job" ]]; then
    dependency_label="$OSWORLD_CHAIN_DEPENDENCY:$previous_job"
    dependency_args+=(--dependency="$dependency_label")
  fi

  submission="$(
    sbatch --parsable \
      --export=ALL \
      --chdir="$RL_ROOT" \
      --nodes="$OSWORLD_NUM_NODES" \
      --exclusive \
      "${gres_args[@]}" \
      --account="$SLURM_ACCOUNT" \
      --partition="$SLURM_PARTITION" \
      --time="${OSWORLD_JOB_TIME:-04:00:00}" \
      --job-name="$OSWORLD_JOB_NAME" \
      --output="$segment_root/slurm-%j.out" \
      "${exclude_args[@]}" \
      "${comment_args[@]}" \
      "${dependency_args[@]}" \
      "$RAY_SUB"
  )"
  job_id="${submission%%;*}"
  if ! [[ "$job_id" =~ ^[1-9][0-9]*$ ]]; then
    echo "Unexpected sbatch --parsable output: $submission" >&2
    exit 2
  fi
  if [[ "$OSWORLD_DRIVER_SCRIPT" == driver.sh ]]; then
    printf '%s\n' "$job_id" >&"$writer_fd"
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$segment_name" "$job_id" "$dependency_label" "$segment_root" "$writer_dir" \
    | tee -a "$submission_manifest"
  previous_job="$job_id"
done

printf 'series_root=%s\ncheckpoint_dir=%s\nlast_job=%s\n' \
  "$series_root" "$OSWORLD_CHECKPOINT_DIR" "$previous_job"
