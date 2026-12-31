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
# Layer the Nemotron 4 Shortcut stack onto a NeMo RL base image (built from the repository's docker/Dockerfile at the
# commit the guide names). Run as root in the base container; with pyxis, save the result with --container-save.
#   VLLM_WHEEL=<vllm wheel> bash layer_image.sh
# Optional: AM_REF, FA4_REF (commits), SRC_DIR (clone dir), MANIFEST (file for the package list).
# Every install into an existing environment uses --no-deps unless noted, so the image's pinned torch stack stays.
set -euxo pipefail
: "${VLLM_WHEEL:?set VLLM_WHEEL to the vLLM wheel}"
AM_REF=${AM_REF:-9c5ed96d4a9ffbc7cfd1b2c0f5f1580768c51701}
FA4_REF=${FA4_REF:-b038b4974f26ba3bc8ab3c8b840c60b0432ce39b}
SRC_DIR=${SRC_DIR:-/tmp/n4-src}
MANIFEST=${MANIFEST:-/tmp/image-manifest.txt}
cd /; export UV_LINK_MODE=copy
VLLM_VENVS="/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker /opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
AM_VENV=$(ls -d /opt/ray_venvs/*automodel_policy_worker.AutomodelPolicyWorker)
AMPY=$AM_VENV/bin/python
AM_SRC=/opt/nemo-rl/3rdparty/Automodel-workspace/Automodel
mkdir -p "$SRC_DIR"

fetch() {  # fetch <repo url> <commit> <dir>
  rm -rf "$3"; git init -q "$3"
  git -C "$3" fetch -q --depth 1 "$1" "$2"
  git -C "$3" checkout -q FETCH_HEAD
  git -C "$3" log --oneline -1
}

# 1. AutoModel at AM_REF in the AutoModel worker environment. This install resolves dependencies: AutoModel needs
#    transformers 5.22.2 and the newer CuTe DSL stack.
fetch https://github.com/NVIDIA-NeMo/Automodel.git "$AM_REF" "$SRC_DIR/automodel"
rm -rf "$AM_SRC" && mkdir -p "$AM_SRC" && cp -a "$SRC_DIR/automodel/." "$AM_SRC/"
SETUPTOOLS_SCM_PRETEND_VERSION=0.9.0+main.${AM_REF:0:7} uv pip install --no-config --python "$AMPY" --no-deps --no-build-isolation -e "$AM_SRC"
uv pip install --no-config --python "$AMPY" "transformers==5.22.2" "nvidia-cutlass-dsl==4.8.0" "quack-kernels==0.6.5" "nvidia-cudnn-frontend>=1.30.0"
# Runtime dependencies that the --no-deps AutoModel install skips: zephon and meteorjson (nemo-automodel) and pynvml (deep_ep).
# zephon's own dependencies are left out, as in the reference image.
uv pip install --no-config --python "$AMPY" --no-deps "zephon==0.3.0" "meteorjson==3.13.0" "pynvml==13.0.1"
# The step above downgrades NVSHMEM, NCCL, cuBLAS and cuDNN. Restore the base image's versions, which DeepEP and HybridEP
# in this environment are built against.
uv pip install --no-config --python "$AMPY" --no-deps "nvidia-nvshmem-cu13==3.7.2" "nvidia-nccl-cu13==2.30.7" "nvidia-cublas==13.8.2.12" "nvidia-cudnn-cu13==9.26.0.51"

# 2. FlashAttention-4 from source at FA4_REF, the ref AutoModel's Dockerfile pins. The flash-attn-4 4.0.0b33 release on PyPI
#    rejects the block-sparse tensors of the Shortcut sparse-attention path above 2,048 tokens.
fetch https://github.com/Dao-AILab/flash-attention.git "$FA4_REF" "$SRC_DIR/flash-attention"
SETUPTOOLS_SCM_PRETEND_VERSION=4.0.0b34.dev0+g${FA4_REF:0:7} uv pip install --no-config --python "$AMPY" --no-deps --reinstall "$SRC_DIR/flash-attention/flash_attn/cute"

# 3. vLLM wheel into both vLLM worker environments.
uv pip install --python /opt/nemo_rl_venv/bin/python patchelf
PATCHELF=/opt/nemo_rl_venv/bin/patchelf
for v in $VLLM_VENVS; do
  PY=$v/bin/python
  uv pip install --no-config --python "$PY" --no-deps --reinstall "$VLLM_WHEEL"
  # The wheel's extension modules call the CUDA driver API without linking libcuda.
  for so in $(find "$v/lib/python3.13/site-packages/vllm" -name "*.so"); do
    if nm -D --undefined-only "$so" 2>/dev/null | grep -qE " U cu[A-Z]"; then
      readelf -d "$so" | grep -q "libcuda.so" || "$PATCHELF" --add-needed libcuda.so.1 "$so"
    fi
  done
  # Install only the packages the wheel needs and the environment lacks. This one resolves their own dependencies.
  uv pip check --python "$PY" 2>&1 | tee /tmp/check.txt | tail -20 || true
  MISSING=$(grep -oE 'requires `[^`]+`, but it.s not installed' /tmp/check.txt | sed -E 's/requires `([^`]+)`.*/\1/' | sort -u || true)
  if [ -n "$MISSING" ]; then echo "$MISSING" | xargs -d '\n' uv pip install --no-config --python "$PY"; fi
  uv pip install --no-config --python "$PY" --no-deps "xgrammar==0.2.9" "opencv-python-headless>=4.13.0" "PyNvVideoCodec>=2.2.4" "instanttensor>=0.2.2"
  # GlmLoop-era configs and the Shortcut config both need transformers 5.22.2 in the vLLM environments.
  uv pip install --no-config --python "$PY" --no-deps "transformers==5.22.2"
done

# 4. Import checks and a package list to compare against the guide's manifest.
$AMPY - <<'PY'
import importlib
for m in ["nemo_automodel", "nemo_automodel.components.models.nemotron_shortcut.model", "flash_attn.cute"]:
    importlib.import_module(m); print("OK", m)
PY
for v in $VLLM_VENVS; do
  $v/bin/python - <<'PY'
import importlib
for m in ["vllm", "vllm.models.nemotron_shortcut", "vllm.entrypoints.llm"]:
    importlib.import_module(m); print("OK", m)
PY
done
: > "$MANIFEST"
for v in $AM_VENV $VLLM_VENVS; do
  echo "## $(basename "$v")" >> "$MANIFEST"
  uv pip list --python "$v/bin/python" 2>/dev/null | sed 1,2d >> "$MANIFEST"
done
chown -R 65532:65532 $AM_VENV $VLLM_VENVS "$AM_SRC"
rm -rf /root/.cache/uv /root/.cache/pip
echo BUILD_OK
