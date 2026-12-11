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

# Install the packages vLLM needs at start-up into the NeMo Gym vLLM server
# environments of the Gym container.
#
# NeMo Gym leaves pycountry and torchvision out of those environments and vLLM imports
# both when a model server starts, so run this on every node that can host one:
#
#   bash tools/install_gym_vllm_deps.sh
#
# Safe to call multiple times.
set -euo pipefail

NEMO_GYM_VENV_DIR="${NEMO_GYM_VENV_DIR:-/opt/gym_venvs}"

shopt -s nullglob
pythons=("$NEMO_GYM_VENV_DIR"/responses_api_models/*/.venv/bin/python)
shopt -u nullglob
if [[ ${#pythons[@]} -eq 0 ]]; then
    echo "[gym-vllm-deps] ERROR: no model server environment found under $NEMO_GYM_VENV_DIR/responses_api_models" >&2
    echo "[gym-vllm-deps] Run this in the Gym container, or set NEMO_GYM_VENV_DIR." >&2
    exit 1
fi

for python in "${pythons[@]}"; do
    if "$python" -c '
import sys
from importlib.util import find_spec

missing = not (find_spec("pycountry") and find_spec("torchvision"))
sys.exit(0 if find_spec("vllm") and missing else 1)
'; then
        # torchvision has to come from the same CUDA build as the torch that is installed.
        torch_build=$("$python" -c '
from importlib.metadata import version

print(version("torch").partition("+")[2])
')
        index_args=()
        if [[ "$torch_build" == cu* ]]; then
            # uv tries an extra index before the default one, so torchvision resolves here.
            index_args=(--extra-index-url "https://download.pytorch.org/whl/$torch_build")
        fi
        # `--no-config` keeps the working directory's uv config (the RL checkout's [tool.uv]) out of
        # this install; the pins match NeMo Gym's opt-in set (docker/excluded_deps/pyproject.toml).
        echo "[gym-vllm-deps] Installing pycountry and torchvision for $python..."
        uv pip install --no-config "${index_args[@]}" --python "$python" \
            "pycountry==26.2.16" \
            "torchvision==0.28.0"
    fi
done

echo "[gym-vllm-deps] Done."
