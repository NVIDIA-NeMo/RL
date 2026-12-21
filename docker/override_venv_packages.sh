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

# Install <overrides dir>/<extra>.txt over the locked packages in every worker venv that
# carries that extra, or that is built from that backend's own project (packages/<extra>,
# as the vLLM venvs are). Rules and limits: fern/versions/nightly/pages/docker.md,
# "Overriding Packages in the Worker Venvs".
#
# Usage: override_venv_packages.sh <actor venvs tsv> <overrides dir>
#   <actor venvs tsv>  rows of "<venv name>\t<stage>\t<extras>", e.g. /opt/actor_venvs.tsv
#   <overrides dir>    holds one requirements file per extra, named <extra>.txt
#   NEMO_RL_VENV_DIR   the directory that holds the worker venvs

set -euo pipefail

actor_venvs_tsv="$1"
overrides_dir="$2"

# override_venv_packages <requirements file named <extra>.txt>
override_venv_packages() {
    local requirements_file="$1" extra check_imports=""
    extra="$(basename "${requirements_file}" .txt)"
    # Import the Triton kernels each venv compiles: Triton 3.9 rejects a bad autotune key at import.
    case "${extra}" in
        vllm) check_imports=", vllm, transformers.audio_utils" ;;
        automodel) check_imports=", nemo_automodel.components._peft.lora_kernel, fla.ops.gated_delta_rule" ;;
        mcore) check_imports=", fla.ops.gated_delta_rule" ;;
    esac
    local venv_name _ extras venv_python venv_site venv_ptxas overridden=0
    while IFS=$'\t' read -r venv_name _ extras; do
        if [[ " $extras " != *" ${extra} "* && " $extras " != *" packages/${extra} "* ]]; then
            continue
        fi
        overridden=$((overridden + 1))
        venv_python="${NEMO_RL_VENV_DIR}/${venv_name}/bin/python"
        # --no-config: pyproject.toml's override-dependencies would pin these back.
        # unsafe-best-match: an index a file adds mirrors only some packages, so each
        # package must be free to come from whichever index has the requested version.
        UV_LINK_MODE=hardlink uv pip install --no-config \
            --python "${venv_python}" \
            --default-index https://pypi.org/simple \
            --index-strategy unsafe-best-match \
            --overrides "${requirements_file}" \
            --requirement "${requirements_file}"
        # flashinfer points Triton at the ptxas on PATH (the base image's CUDA toolkit)
        # unless TRITON_PTXAS_BLACKWELL_PATH is already set. That ptxas can be older than
        # the overridden packages need, so keep Triton on the ptxas its own wheel ships.
        venv_site="$("${venv_python}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
        venv_ptxas="${venv_site}/triton/backends/nvidia/bin/ptxas-blackwell"
        if [[ -x "${venv_ptxas}" ]]; then
            echo "import os; os.environ.setdefault('TRITON_PTXAS_BLACKWELL_PATH', '${venv_ptxas}')" \
                > "${venv_site}/nemo_rl_venv_override.pth"
        fi
        "${venv_python}" -c \
            "import os, torch, triton${check_imports}; print('venv override [${extra}]:', torch.__version__, torch.version.cuda, triton.__version__, os.environ.get('TRITON_PTXAS_BLACKWELL_PATH'))"
    done < "${actor_venvs_tsv}"
    if (( overridden == 0 )); then
        echo "venv override [${extra}]: no venv has the ${extra} extra or project (${requirements_file})" >&2
        return 1
    fi
}

# A mistyped directory must fail the build, not produce an image without the overrides.
shopt -s nullglob
requirements_files=("${overrides_dir}"/*.txt)
shopt -u nullglob
if (( ${#requirements_files[@]} == 0 )); then
    echo "VENV_PACKAGE_OVERRIDES_DIR=${overrides_dir} has no <extra>.txt file" >&2
    exit 1
fi
for requirements_file in "${requirements_files[@]}"; do
    override_venv_packages "${requirements_file}"
done
