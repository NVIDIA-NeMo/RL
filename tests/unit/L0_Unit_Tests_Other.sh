# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

#!/bin/bash
# Shard: Catch-all for everything not in other shards
# Covers: experience (base), utils, tools, evals, rewards, root-level tests
# Extra-marked tests are picked up by their respective shards (Mcore, Automodel, etc.)

source "$(dirname "${BASH_SOURCE[0]}")/run_unit_shard_common.sh"

IGNORE=(
    "--ignore=unit/models/"
    "--ignore=unit/environments/"
    "--ignore=unit/algorithms/"
    "--ignore=unit/data/"
    "--ignore=unit/distributed/"
    # CPU-only config checks; the cpu-config-tests job in cicd-main.yml runs these
    # on a GitHub-hosted runner before any GPU job starts.
    "--ignore=unit/test_recipes_and_test_suites.py"
    "--ignore=unit/test_config_validation.py"
)

uv run --no-sync bash -x ./tests/run_unit.sh "unit/" "${IGNORE[@]}" "${EXCLUDED_UNIT_TESTS[@]}" --cov=nemo_rl --cov-report=term-missing --cov-report=json --hf-gated

# Skip research tests in fast mode
if [[ "${FAST:-0}" != "1" ]]; then
    # `--locked` overrides UV_FROZEN, so pass `--frozen` when UV_FROZEN is set (as in the CI shards).
    case "${UV_FROZEN:-}" in 1|true|yes|on) LOCK_FLAG=--frozen ;; *) LOCK_FLAG=--locked ;; esac
    for i in research/*/tests/unit; do
        [[ -d "$i" ]] || continue
        project_dir=$(dirname "$(dirname "$i")")
        pushd "$project_dir"
        uv sync $LOCK_FLAG --group test
        uv run --no-sync pytest tests/unit
        popd
    done
fi
