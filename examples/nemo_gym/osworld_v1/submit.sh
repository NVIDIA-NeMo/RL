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
IFS= read -r -d '' RL_ROOT < <(readlink -ez -- "$SCRIPT_DIR/../../..") || exit 2
RAY_SUB="$RL_ROOT/ray.sub"

usage() {
  cat <<EOF
Usage: $0 [ENV_FILE]

ENV_FILE defaults to $SCRIPT_DIR/.env. Start from env.example and keep the
result outside git because it contains the OpenSandbox API key.
Relative paths, including bare names, refer to the current directory.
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
# Source the file we check below. Bash otherwise searches PATH for bare names.
if [[ "$ENV_FILE" != /* ]]; then
  ENV_FILE="./$ENV_FILE"
fi
if [[ ! -r "$ENV_FILE" ]]; then
  echo "Environment file is not readable: $ENV_FILE" >&2
  usage >&2
  exit 2
fi

# The shared file supplies site settings, not a replacement for the CLI request.
readonly requested_dry_run="${OSWORLD_SUBMIT_DRY_RUN-0}"
readonly requested_driver="${OSWORLD_DRIVER_SCRIPT:-driver.sh}"
readonly requested_mode="${OSWORLD_EVAL_MODE:-}"
readonly requested_shard="${OSWORLD_GRPO_VAL_DATA_OVERRIDE:-}"
set -a
source "$ENV_FILE"
set +a
case "$requested_dry_run:${OSWORLD_SUBMIT_DRY_RUN-0}" in
  0:0) OSWORLD_SUBMIT_DRY_RUN=0 ;;
  1:0|0:1|1:1) OSWORLD_SUBMIT_DRY_RUN=1 ;;
  *) echo "OSWORLD_SUBMIT_DRY_RUN must be 0 or 1" >&2; exit 2 ;;
esac
case "${NRL_FORCE_REBUILD_VENVS:-}" in
  ""|0|[Ff][Aa][Ll][Ss][Ee]) ;;
  *)
    echo "Unset NRL_FORCE_REBUILD_VENVS: OSWorld runs the driver from a prebuilt worker venv. Use a matching NeMo RL image (see DEPLOYMENT.md)." >&2
    exit 2
    ;;
esac
if [[ "$requested_driver" == eval_driver.sh ]]; then
  export OSWORLD_EVAL_MODE="$requested_mode"
  if [[ -n "$requested_shard" ]]; then
    export OSWORLD_GRPO_VAL_DATA="$requested_shard"
  fi
fi

OSWORLD_DRIVER_SCRIPT="$requested_driver"
OSWORLD_JOB_NAME="${OSWORLD_JOB_NAME:-osw-v1-b8k8}"
case "$OSWORLD_DRIVER_SCRIPT" in
  driver.sh)
    # Writer records contain local job IDs. A different controller can reuse them.
    if [[ -n "${SBATCH_CLUSTERS:-}" || -n "${SLURM_CLUSTERS:-}" ]]; then
      echo "Submit training on the checkpoint writer's cluster with SBATCH_CLUSTERS and SLURM_CLUSTERS unset" >&2
      exit 2
    fi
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

validate_mount_path() {
  if [[ "$1" == *[,:[:space:]]* ]]; then
    echo "Pyxis mount paths cannot contain commas, colons, or whitespace: $1" >&2
    exit 2
  fi
}

canonical_path() {
  # A command substitution would strip trailing newlines, even on a symlink target.
  local resolved
  if ! IFS= read -r -d '' resolved < <(readlink -ez -- "$1"); then
    echo "Cannot resolve path: $1" >&2
    return 2
  fi
  validate_mount_path "$resolved"
  printf '%s\n' "$resolved"
}

canonical_file() {
  local path="$1"
  if [[ ! -f "$path" || ! -r "$path" ]]; then
    echo "Required file is missing or unreadable: $path" >&2
    exit 2
  fi
  canonical_path "$path"
}

canonical_dataset() {
  local path
  path="$(canonical_file "$1")" || return 2
  # Datasets expands patterns even when the literal file also exists.
  if [[ "$path" == *'*'* || "$path" == *'?'* || "$path" == *'['* ]]; then
    echo "Dataset paths cannot contain '*', '?' or '[': $path" >&2
    return 2
  fi
  if [[ ! -s "$path" ]]; then
    echo "Dataset is empty: $path" >&2
    return 2
  fi
  printf '%s\n' "$path"
}

canonical_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "Required directory does not exist: $path" >&2
    exit 2
  fi
  canonical_path "$path"
}

create_dir() {
  validate_mount_path "$1"
  mkdir -p -- "$1"
  canonical_dir "$1"
}

validate_mount_path "$RL_ROOT"
export CONTAINER
CONTAINER="$(canonical_file "$CONTAINER")"
if [[ ! -s "$CONTAINER" ]]; then
  echo "CONTAINER must be a nonempty image: $CONTAINER" >&2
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
  OSWORLD_GRPO_TRAIN_DATA="$(canonical_dataset "$OSWORLD_GRPO_TRAIN_DATA")"
else
  export OSWORLD_GRPO_VAL_DATA
  OSWORLD_GRPO_VAL_DATA="$(canonical_dataset "$OSWORLD_GRPO_VAL_DATA")"
fi
if [[ "$OSWORLD_DRIVER_SCRIPT" == "eval_driver.sh" && "${OSWORLD_EVAL_MODE:-}" == "checkpoint" ]]; then
  export OSWORLD_EVAL_CHECKPOINT_DIR
  OSWORLD_EVAL_CHECKPOINT_DIR="$(canonical_dir "$OSWORLD_EVAL_CHECKPOINT_DIR")"
fi

if [[ ! -f "$NANO_OMNI_MODEL_NAME/config.json" || ! -r "$NANO_OMNI_MODEL_NAME/config.json" || ! -s "$NANO_OMNI_MODEL_NAME/config.json" ]]; then
  echo "Missing, unreadable or empty model configuration: $NANO_OMNI_MODEL_NAME/config.json" >&2
  exit 2
fi
if [[ ! -f "$RAY_SUB" || ! -r "$RAY_SUB" ]]; then
  echo "Cannot read Ray launcher: $RAY_SUB" >&2
  exit 2
fi
MEGATRON_BRIDGE_ROOT="$RL_ROOT/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
if [[ ! -f "$MEGATRON_BRIDGE_ROOT/src/megatron/bridge/__init__.py" ]] \
  || [[ ! -f "$MEGATRON_BRIDGE_ROOT/3rdparty/Megatron-LM/megatron/core/__init__.py" ]]; then
  echo "Megatron-Bridge submodules are not initialized." >&2
  echo "Run: git submodule update --init --recursive 3rdparty/Megatron-Bridge-workspace/Megatron-Bridge" >&2
  exit 2
fi

if [[ -n "${SBATCH_ARRAY_INX:-}" ]]; then
  echo "Unset SBATCH_ARRAY_INX: each segment must have exactly one Slurm job" >&2
  exit 2
fi
# sbatch --export=ALL does not override srun's separate step filter.
step_export="${SRUN_EXPORT_ENV-${SLURM_EXPORT_ENV-ALL}}"
if [[ "${step_export^^}" != ALL ]]; then
  echo "Ray steps require the OSWorld environment. Check SRUN_EXPORT_ENV and SLURM_EXPORT_ENV: only ALL or unset is supported." >&2
  exit 2
fi
# Record the job ID while holding the writer lock, not after the job finishes.
unset SBATCH_WAIT
OSWORLD_CHAIN_LENGTH="${OSWORLD_CHAIN_LENGTH:-1}"
if ! [[ "$OSWORLD_CHAIN_LENGTH" =~ ^[1-9][0-9]*$ ]]; then
  echo "OSWORLD_CHAIN_LENGTH must be a positive integer" >&2
  exit 2
fi
if [[ -n "${OSWORLD_GRPO_MAX_STEPS:-}" && ! "$OSWORLD_GRPO_MAX_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "OSWORLD_GRPO_MAX_STEPS must be a positive integer" >&2
  exit 2
fi
if [[ "$OSWORLD_DRIVER_SCRIPT" == driver.sh && -n "${OSWORLD_STORAGE_UNIT_PLACEMENT:-}" &&
      "$OSWORLD_STORAGE_UNIT_PLACEMENT" =~ (^|,)[[:space:]]*(,|$) ]]; then
  echo "OSWORLD_STORAGE_UNIT_PLACEMENT cannot contain an empty cluster name" >&2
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
export OSWORLD_CHAIN_LENGTH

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

OSWORLD_RESULTS_ROOT="$(create_dir "$OSWORLD_RESULTS_ROOT")"
export OSWORLD_RESULTS_ROOT

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_name="${OSWORLD_RUN_NAME:-${OSWORLD_RUN_PREFIX:-osworld-v1-cc-b8k8}-$timestamp}"
if [[ "$run_name" == */* || "$run_name" == . || "$run_name" == .. ]]; then
  echo "OSWORLD_RUN_NAME must name a single child directory: $run_name" >&2
  exit 2
fi
series_root="${OSWORLD_SERIES_ROOT:-$OSWORLD_RESULTS_ROOT/$run_name}"
validate_mount_path "$series_root"
if [[ "$OSWORLD_DRIVER_SCRIPT" == eval_driver.sh && -z "${OSWORLD_SERIES_ROOT:-}" && -z "${OSWORLD_RUN_NAME:-}" ]]; then
  # Independent eval shards can start in the same second.
  series_root="$(mktemp -d "$series_root.XXXXXXXX")"
fi
series_root="$(create_dir "$series_root")"
# Slurm expands percent tokens and removes backslashes from output paths.
if [[ "$series_root" == *%* || "$series_root" == *'\'* ]]; then
  echo "Slurm log directories cannot contain '%' or backslashes: $series_root" >&2
  exit 2
fi
mkdir -p -- "$series_root/segments"
export OSWORLD_SERIES_ROOT="$series_root"

OSWORLD_CHECKPOINT_DIR="$(create_dir "${OSWORLD_CHECKPOINT_DIR:-$series_root/checkpoints}")"
OSWORLD_CACHE_ROOT="$(create_dir "${OSWORLD_CACHE_ROOT:-$OSWORLD_RESULTS_ROOT/.cache}")"
OSWORLD_RUNTIME_LIB_DIR="$(create_dir "${OSWORLD_RUNTIME_LIB_DIR:-$OSWORLD_CACHE_ROOT/runtime-libs}")"
OSWORLD_GYM_VENV_DIR="$(create_dir "${OSWORLD_GYM_VENV_DIR:-$OSWORLD_CACHE_ROOT/gym-venvs}")"
export OSWORLD_CHECKPOINT_DIR OSWORLD_CACHE_ROOT OSWORLD_RUNTIME_LIB_DIR OSWORLD_GYM_VENV_DIR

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

mapfile -t runtime_libs < "$SCRIPT_DIR/runtime_libs.txt"
for library in "${runtime_libs[@]}"; do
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

declare -A identity_mounts=()
mount_specs=("$RL_ROOT:/opt/nemo-rl")
add_identity_mount() {
  local path="$1"
  local mounted_path
  if [[ ! -d "$path" ]]; then
    path="$(dirname -- "$path")"
  fi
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
  OSWORLD_UV_BIN_DIR="$(canonical_dir "$OSWORLD_UV_BIN_DIR")"
  export OSWORLD_UV_BIN_DIR
  if [[ ! -f "$OSWORLD_UV_BIN_DIR/uv" || ! -x "$OSWORLD_UV_BIN_DIR/uv" ]]; then
    echo "Missing uv executable: $OSWORLD_UV_BIN_DIR/uv" >&2
    exit 2
  fi
  add_identity_mount "$OSWORLD_UV_BIN_DIR"
fi
if [[ -n "${OSWORLD_HF_HOME:-}" ]]; then
  OSWORLD_HF_HOME="$(create_dir "$OSWORLD_HF_HOME")"
  export OSWORLD_HF_HOME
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
# OmegaConf's oc.env defaults only apply when the variable is absent.
for name in OSWORLD_POOL_REF OSWORLD_MAX_STEPS OSWORLD_MAX_PARALLEL_ROLLOUTS \
            OSWORLD_CHECKPOINT_MUST_SAVE_BY OSWORLD_TEMPERATURE \
            OSWORLD_TRAIN_MAX_PHYSICAL_ROWS_PER_DISPATCH OSWORLD_LOGPROB_MAX_PHYSICAL_ROWS_PER_DISPATCH; do
  if [[ -z "${!name:-}" ]]; then
    unset "$name"
  fi
done

exclude_args=()
if [[ -n "${OSWORLD_EXCLUDE_NODES:-}" ]]; then
  exclude_args+=(--exclude="$OSWORLD_EXCLUDE_NODES")
fi
gres_args=()
# An empty OSWORLD_SBATCH_GRES must also suppress sbatch's environment default.
unset SBATCH_GRES
if [[ -n "${OSWORLD_SBATCH_GRES-gpu:8}" ]]; then
  gres_args+=(--gres="${OSWORLD_SBATCH_GRES-gpu:8}")
fi
comment_args=()
if [[ -n "${OSWORLD_REAPER_COMMENT:-}" ]]; then
  comment_args+=(--comment="$OSWORLD_REAPER_COMMENT")
fi

if [[ "$OSWORLD_SUBMIT_DRY_RUN" == "1" ]]; then
  printf 'container=%s\ncontainer_sha256=%s\n' "$CONTAINER" "$actual_container_sha256"
  printf 'dry_run=ok\nseries_root=%s\ncheckpoint_dir=%s\nmounts=%s\n' \
    "$series_root" "$OSWORLD_CHECKPOINT_DIR" "$MOUNTS"
  exit 0
fi
if ! command -v sbatch >/dev/null; then
  echo "sbatch is required for submission" >&2
  exit 2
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
  pending_writer="$writer_dir/.osworld-submitting"
  if [[ -e "$pending_writer" || -L "$pending_writer" ]]; then
    echo "Unconfirmed checkpoint writer: $pending_writer. Check Slurm before retrying (see DEPLOYMENT.md)." >&2
    exit 2
  fi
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
    # A successful queue query can still emit warnings on stderr.
    queue_stderr="$(mktemp -- "$series_root/.squeue.XXXXXXXX")"
    trap 'rm -f -- "$queue_stderr"' EXIT
    # Filters inherited from an interactive shell can hide an active writer even with -j.
    if ! states="$(
      unset SQUEUE_ACCOUNT SQUEUE_NAMES SQUEUE_LICENSES SQUEUE_PARTITION SQUEUE_QOS SQUEUE_STATES SQUEUE_USERS &&
        squeue -a -h -j "$job_ids" -t all -o '%i %T' 2>"$queue_stderr"
    )"; then
      # Slurm reports a purged single job as invalid rather than an empty list.
      diagnostic="$(<"$queue_stderr")"
      if [[ "$job_ids" != *,* && "$diagnostic" == *"Invalid job id specified"* ]]; then
        states=""
      else
        echo "Cannot determine checkpoint writer status: $diagnostic" >&2
        exit 2
      fi
    elif [[ -s "$queue_stderr" ]]; then
      cat "$queue_stderr" >&2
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
  export BASE_LOG_DIR="$segment_root"

  dependency_args=()
  dependency_label=""
  if [[ -n "$previous_job" ]]; then
    dependency_label="$OSWORLD_CHAIN_DEPENDENCY:$previous_job"
    dependency_args+=(--dependency="$dependency_label")
  fi

  if [[ "$OSWORLD_DRIVER_SCRIPT" == driver.sh ]]; then
    # Slurm can accept the job even if the client never receives its ID.
    printf '%s\t%s\n' "$segment_root" "$OSWORLD_JOB_NAME" >"$pending_writer"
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
  )" || {
    status=$?
    echo "Cannot confirm submission of $segment_root. Check Slurm before retrying." >&2
    exit "$status"
  }
  job_id="${submission%%;*}"
  if ! [[ "$job_id" =~ ^[1-9][0-9]*$ ]]; then
    echo "Unexpected sbatch --parsable output: $submission" >&2
    exit 2
  fi
  if [[ "$OSWORLD_DRIVER_SCRIPT" == driver.sh ]]; then
    printf '%s\n' "$job_id" >&"$writer_fd"
    rm -- "$pending_writer"
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$segment_name" "$job_id" "$dependency_label" "$segment_root" "$writer_dir" \
    | tee -a "$submission_manifest"
  # Cancelling a pending afterany segment must not release another writer early.
  if [[ "$OSWORLD_DRIVER_SCRIPT" == driver.sh && "$OSWORLD_CHAIN_DEPENDENCY" == afterany && -n "$previous_job" ]]; then
    previous_job="$job_id:$previous_job"
  else
    previous_job="$job_id"
  fi
done

printf 'series_root=%s\ncheckpoint_dir=%s\nlast_job=%s\n' \
  "$series_root" "$OSWORLD_CHECKPOINT_DIR" "$job_id"
