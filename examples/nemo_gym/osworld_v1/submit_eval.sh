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

usage() {
  cat <<EOF
Usage: $0 {sft|checkpoint} [ENV_FILE] [VAL_DATA]

ENV_FILE defaults to $SCRIPT_DIR/.env.
Supply validation data with VAL_DATA or OSWORLD_GRPO_VAL_DATA.
VAL_DATA takes precedence and can select a single shard.
Checkpoint evaluation also requires OSWORLD_EVAL_CHECKPOINT_DIR.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if (( $# < 1 || $# > 3 )); then
  usage >&2
  exit 2
fi

case "$1" in
  sft|checkpoint)
    export OSWORLD_EVAL_MODE="$1"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

export OSWORLD_DRIVER_SCRIPT=eval_driver.sh
export OSWORLD_JOB_NAME="${OSWORLD_JOB_NAME:-osw-v1-eval}"
export OSWORLD_RUN_PREFIX="${OSWORLD_RUN_PREFIX:-osworld-v1-${OSWORLD_EVAL_MODE}-eval}"
unset OSWORLD_GRPO_VAL_DATA_OVERRIDE
if (( $# == 3 )); then
  if [[ -z "$3" ]]; then
    echo "VAL_DATA must not be empty when provided" >&2
    exit 2
  fi
  export OSWORLD_GRPO_VAL_DATA_OVERRIDE="$3"
fi

exec "$SCRIPT_DIR/submit.sh" "${2:-$SCRIPT_DIR/.env}"
