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

: "${OSWORLD_COMPONENT_PYTHON:?}"
: "${OSWORLD_DRIVER_PYTHON:?}"
: "${OSWORLD_GYM_ROOT:?}"
: "${NEMO_GYM_VENV_DIR:?}"

agent_dir="$OSWORLD_GYM_ROOT/responses_api_agents/osworld_agent"
agent_venv="$NEMO_GYM_VENV_DIR/responses_api_agents/osworld_agent/.venv"
agent_python="$agent_venv/bin/python"
model_dir="$OSWORLD_GYM_ROOT/responses_api_models/vllm_model"
model_venv="$NEMO_GYM_VENV_DIR/responses_api_models/vllm_model/.venv"
environment_dir="$OSWORLD_GYM_ROOT/environment_servers/legacy_agent"
environment_venv="$NEMO_GYM_VENV_DIR/environment_servers/legacy_agent/.venv"
driver_ray_version="$("$OSWORLD_DRIVER_PYTHON" -c 'import ray; print(ray.__version__)')"
setup_helper="$OSWORLD_GYM_ROOT/nemo_gym/utils/venv_setup.py"
locked_env="$OSWORLD_GYM_ROOT/nemo_gym/server_runtime/supervisor/_locked_env.py"
runtime_checker="$agent_dir/runtime_dependencies.py"
runtime_installer="$agent_dir/install_optional_runtime_deps.sh"

for component_dir in "$agent_dir" "$model_dir" "$environment_dir"; do
  test -r "$component_dir/pyproject.toml"
  test -r "$component_dir/uv.lock"
done
test -r "$setup_helper"
test -r "$locked_env"
test -r "$runtime_checker"
test -x "$runtime_installer"
uv --version

# Gym can reuse these venvs without syncing them again, including for tracing.
requirements="$("$OSWORLD_DRIVER_PYTHON" -c '
from nemo_gym.telemetry.setup import server_venv_requirements
for requirement in server_venv_requirements():
    print(requirement)
')"
requirement_args=()
while IFS= read -r requirement; do
  if [[ -n "$requirement" ]]; then
    requirement_args+=(--requirement "$requirement")
  fi
done <<< "$requirements"

# Gym tries the component lock first. If its Ray version or telemetry packages
# conflict with the driver's, Gym resolves again with the inherited requirements.
sync_component() {
  local component_dir="$1"
  local venv="$2"
  local ready_check="$3"
  local sync install="" probe runtime_check=""
  printf -v sync '%q ' "$OSWORLD_DRIVER_PYTHON" "$locked_env" \
    --project "$component_dir" --venv "$venv" --python "$OSWORLD_COMPONENT_PYTHON" \
    --constraint "ray==$driver_ray_version" "${requirement_args[@]}"
  if [[ "$component_dir" == "$agent_dir" ]]; then
    # The optional installer can sync the same venv. Keep it and both final
    # probes under Gym's lock, before the setup-complete marker is published.
    printf -v install '%q ' bash "$runtime_installer" "$agent_venv"
    printf -v runtime_check '%q ' "$agent_python" "$runtime_checker" check
  fi
  printf -v probe '%q ' "$venv/bin/python" -c "$ready_check" "$driver_ray_version"
  "$OSWORLD_COMPONENT_PYTHON" "$setup_helper" --venv "$venv" --command "set -euo pipefail
$sync
$install
$probe
$runtime_check"
}

sync_component "$agent_dir" "$agent_venv" '
import ray
import sys

if ray.__version__ != sys.argv[1]:
    raise RuntimeError(
        f"OSWorld agent Ray {ray.__version__} does not match cluster Ray {sys.argv[1]}"
    )
print("osworld-agent-ray-ready", ray.__version__)
'
sync_component "$model_dir" "$model_venv" \
  'import aiohttp, fastapi, nemo_gym; print("osworld-policy-model-venv-ready")'
sync_component "$environment_dir" "$environment_venv" \
  'import fastapi, nemo_gym; print("osworld-environment-server-venv-ready")'
