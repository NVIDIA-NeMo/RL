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
# Build a vLLM wheel from source inside the NeMo RL base image, using its vLLM worker environment (torch and CUDA
# stay as the image has them). Run as root in the base container.
#   VLLM_REF=<commit> OUT_DIR=<dir for the wheel> [SRC_DIR=<clone dir>] bash build_vllm_wheel.sh
set -euxo pipefail
: "${VLLM_REF:?set VLLM_REF to the vLLM commit}" "${OUT_DIR:?set OUT_DIR to the wheel output directory}"
SRC_DIR=${SRC_DIR:-/tmp/vllm-src}
export UV_LINK_MODE=copy
VPY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker/bin/python

/usr/local/cuda/bin/nvcc --version | tail -2
if [ ! -d "$SRC_DIR/.git" ]; then git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$SRC_DIR"; fi
cd "$SRC_DIR"
git fetch origin "$VLLM_REF" || true
git checkout -f "$VLLM_REF"
git log --oneline -1
apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends libdw-dev
uv pip install --python "$VPY" "setuptools>=78.1.1,<81.0.0" setuptools-scm "setuptools-rust>=1.9.0" wheel jinja2 "packaging>=24.2" ninja cmake
# TORCH_CUDA_ARCH_LIST 10.0 is Blackwell (GB200).
export CUDA_HOME=/usr/local/cuda VLLM_TARGET_DEVICE=cuda TORCH_CUDA_ARCH_LIST="10.0" MAX_JOBS=16 NVCC_THREADS=2
export PATH=/root/.cargo/bin:$PATH
mkdir -p "$OUT_DIR"
uv build --wheel --no-build-isolation --python "$VPY" --out-dir "$OUT_DIR" .
ls -l "$OUT_DIR"
echo WHEEL_OK
