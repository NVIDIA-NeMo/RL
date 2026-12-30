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

# Install the LGPL-licensed packages that are NOT shipped in the NeMo-RL container:
# pycountry (vLLM serving a VLM), soxr (audio resampling), num2words (SmolVLM) and
# easydict (remote model code such as DeepSeek-OCR served by SGLang).
#
#   bash tools/install_excluded_deps.sh
#
# Covers the base environment and every Ray worker environment that already exists;
# run it again after a new one is created. Safe to call multiple times.
set -euo pipefail

# --no-config bypasses pyproject.toml's exclusions, so the versions are restated here.
PACKAGES=("pycountry==26.2.16" "soxr==1.1.0" "num2words==0.5.14" "easydict==1.13")
UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$(dirname "${BASH_SOURCE[0]}")/../.venv}"
NEMO_RL_VENV_DIR="${NEMO_RL_VENV_DIR:-/opt/ray_venvs}"

shopt -s nullglob
pythons=("$UV_PROJECT_ENVIRONMENT/bin/python" "$NEMO_RL_VENV_DIR"/*/bin/python)
shopt -u nullglob

for python in "${pythons[@]}"; do
    if [[ -x "$python" ]] && ! "$python" -c 'import easydict, num2words, pycountry, soxr' 2>/dev/null; then
        echo "[excluded-deps] Installing ${PACKAGES[*]} for $python..."
        # Worker environments are built by `uv venv` without `--seed`, so they have no pip.
        uv pip install --no-config --python "$python" "${PACKAGES[@]}"
    fi
done

echo "[excluded-deps] Done."
