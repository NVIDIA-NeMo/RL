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

set -euxo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(realpath "$SCRIPT_DIR/..")"

# Assert a `sed -i` patch target exists before patching. `sed` exits 0 even when
# the pattern doesn't match, so if TRT-LLM upstream changes these files our
# patches would silently no-op and the build would fail later in an obscure way.
# Fail loudly here instead. Args: <file> <fixed-string-pattern>.
assert_patch_target() {
    grep -qF -- "$2" "$1" || {
        echo "[ERROR] Expected patch target not found in $1 (did TRT-LLM upstream change?):" >&2
        echo "          $2" >&2
        exit 1
    }
}

show_ccache_status() {
    local phase=$1

    echo "[TRTLLM_CCACHE] status ${phase}:"
    # Includes cache size, limits, hit rates, misses, errors, and uncacheable
    # calls. Prefix every line so the outer uv log filter can retain this
    # output without also exposing unrelated verbose build-backend chatter.
    ccache --show-stats --verbose | sed -u 's/^/[TRTLLM_CCACHE] /'
}

filter_ninja_progress() {
    # NINJA_STATUS below emits machine-readable progress markers. Collapse
    # thousands of per-edge lines into the first edge, 5% milestones, and the
    # final edge while tee keeps the unfiltered output for failure diagnostics.
    awk '
        BEGIN {
            last_bucket = -1
            last_finished = -1
            last_total = -1
        }
        /^NINJA_PROGRESS:/ {
            split($0, fields, ":")
            finished = fields[2] + 0
            total = fields[3] + 0
            percent = fields[4]
            gsub(/[^0-9]/, "", percent)
            if (total != last_total || finished < last_finished) {
                last_bucket = -1
            }
            bucket = int((percent + 0) / 5)
            if (bucket > last_bucket || finished == total) {
                printf "Ninja progress: %d/%d (%d%%)\n", finished, total, percent
                fflush()
                last_bucket = bucket
            }
            last_finished = finished
            last_total = total
        }
    '
}

# Required positional arguments: the fork URL and commit ref to build.
# This is purely a build script — it does not resolve defaults. The caller owns
# the source of truth (the PEP 517 backend _backend.py reads them from the
# [tool.trtllm] table of the workspace pyproject.toml and passes them here).
if [[ $# -lt 2 || -z "${1:-}" || -z "${2:-}" ]]; then
    echo "[ERROR] Usage: $0 <GIT_URL> <GIT_REF>" >&2
    echo "        Both the TensorRT-LLM fork URL and commit ref are required." >&2
    exit 1
fi
GIT_URL=$1
GIT_REF=$2

BUILD_DIR=$(realpath "$SCRIPT_DIR/../3rdparty")/TensorRT-LLM
if [[ -e "$BUILD_DIR" ]]; then
  echo "[ERROR] $BUILD_DIR already exists. Please remove or move it before running this script."
  exit 1
fi

# Directory where the built wheel is written. Set by _backend.py when called
# via uv; defaults to /opt/trtllm_wheels when run standalone.
WHEEL_OUTPUT_DIR=${WHEEL_OUTPUT_DIR:-/opt/trtllm_wheels}
mkdir -p "$WHEEL_OUTPUT_DIR"

echo "Building TensorRT-LLM from:"
echo "  TRT-LLM Git URL: $GIT_URL"
echo "  TRT-LLM Git ref: $GIT_REF"

# git-lfs is required because TRT-LLM ships its `internal_cutlass_kernels`
# static archives (~67MB on aarch64, ~66MB on x86_64) as LFS-tracked .tar.xz
# files. Without LFS, the working tree contains 130-byte pointer stubs and
# cpp/tensorrt_llm/CMakeLists.txt aborts with "internal_cutlass_kernels library
# is truncated or incomplete".
#
# We fetch git-lfs as a static binary from the upstream GitHub release rather
# than via apt, so the build is reproducible on hosts without root / apt
# (matches Stage 2 (CMake) and Stage 3 (uv) which are also installer-based).
if ! command -v git-lfs >/dev/null 2>&1; then
    echo "Installing git-lfs (static binary, apt-free)..."
    LFS_VER=3.8.0
    LFS_ARCH=$(uname -m | sed 's/aarch64/arm64/;s/x86_64/amd64/')
    LFS_TGZ="/tmp/git-lfs-${LFS_VER}.tar.gz"
    curl --retry 3 --retry-delay 2 -fsSL -o "$LFS_TGZ" \
        "https://github.com/git-lfs/git-lfs/releases/download/v${LFS_VER}/git-lfs-linux-${LFS_ARCH}-v${LFS_VER}.tar.gz"
    LFS_TMP=$(mktemp -d)
    tar -xzf "$LFS_TGZ" -C "$LFS_TMP" --strip-components=1
    install -m 755 "$LFS_TMP/git-lfs" /usr/local/bin/git-lfs
    rm -rf "$LFS_TMP" "$LFS_TGZ"
fi
git lfs install --skip-repo

# Clone TRT-LLM + LFS pull + submodules
# `--branch` only accepts branch/tag names, not commit hashes.
# Use init + fetch --depth=1 <hash> to get a shallow clone at a specific commit.
echo "Cloning TensorRT-LLM..."
# A private fork is cloned over ssh via the TRT-LLM RUN's --mount=type=ssh.
# Inside Docker the known_hosts file is empty, so the host-key check would
# fail. Exported because git lfs pull and git submodule update run after the
# fetch and clone over the same transport.
export GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
git init "$BUILD_DIR"
git -C "$BUILD_DIR" remote add origin "$GIT_URL"
git -C "$BUILD_DIR" fetch --depth=1 origin "$GIT_REF"
git -C "$BUILD_DIR" checkout FETCH_HEAD
cd "$BUILD_DIR"
echo "Fetching LFS objects (internal_cutlass_kernels archives)..."
git lfs pull
git submodule update --init --recursive --depth=1

# requirements.txt patches:
#   - remove `setuptools<80` ceiling. Modern setuptools (>=80) is required by
#     several of our other dependencies (e.g. transformer-engine build deps);
#     downgrading creates an unresolvable conflict in the venv.
assert_patch_target requirements.txt 'setuptools<80'
sed -i 's|^setuptools<80$|setuptools|' requirements.txt

#   - drop PyNvVideoCodec. It bundles royalty-sensitive FFmpeg codecs (excluded
#     globally in root pyproject.toml override-dependencies), and older pins
#     (e.g. ~=2.1.0) also lacked cp313 wheels. Nothing in this build path
#     decodes video. Not asserted: older refs legitimately lack the line.
sed -i '/^PyNvVideoCodec/d' requirements.txt

#   - drop nvidia-modelopt (preventive). build_wheel.py installs
#     requirements-dev.txt into the already-populated nemo-rl venv, so pip can
#     mutate the runtime environment uv built. The rubin ref pins
#     `nvidia-modelopt[torch]~=0.39.0` (i.e. <0.40) while the root pyproject
#     installs modelopt from a git rev reporting 0.46.0.dev*, so pip would
#     either fail to resolve or silently downgrade a package uv owns. modelopt
#     is a runtime dependency the wheel build does not need pinned. Not
#     asserted: refs after rc23 dropped the line, so it may legitimately not
#     match.
sed -i '/^nvidia-modelopt/d' requirements.txt

# cutlass_kernels/CMakeLists.txt invokes `setup_library.py develop --user`,
# which (a) requires a setup.py shim and (b) the `--user` flag is invalid
# inside a venv. Rewrite the COMMAND to copy setup_library.py to setup.py
# (so `develop` finds a buildable target) and drop `--user`.
assert_patch_target cpp/tensorrt_llm/kernels/cutlass_kernels/CMakeLists.txt \
    'COMMAND ${Python3_EXECUTABLE} setup_library.py develop --user'
sed -i 's|COMMAND \${Python3_EXECUTABLE} setup_library.py develop --user|COMMAND bash -c "cp -f setup_library.py setup.py \&\& \${Python3_EXECUTABLE} setup_library.py develop"|' \
    cpp/tensorrt_llm/kernels/cutlass_kernels/CMakeLists.txt

# SM arch list. Sourced from BUILD_CUSTOM_TRTLLM_ARCH so it stays in sync with
# _backend.py, which folds the same value into the wheel cache key (a change to
# the arch list must invalidate the cached wheel). The default below MUST match
# _backend.py's _DEFAULT_ARCH.
#   90-real;100-real;103-real: Hopper (H100 sm_90), Blackwell (GB200/B200
#             sm_100), and Blackwell-Ultra (GB300/B300 sm_103). Other SKUs
#             (A100 sm_80, L40 sm_89, RTX 50-series sm_120, Rubin sm_107) need
#             this list set via BUILD_CUSTOM_TRTLLM_ARCH.
ARCH="${BUILD_CUSTOM_TRTLLM_ARCH:-90-real;100-real;103-real}"

# nvshmem doesn't accept the 'f' suffix CMake >= 3.31 generates for Blackwell
# ('100f-real'). Substitute bare archs, derived from ARCH, for the nvshmem cmake
# call only; DeepEP kernels keep the full arch string for FP4 support.
#
# The semicolons MUST stay backslash-escaped. This lands inside the
# CMAKE_CACHE_ARGS list of an ExternalProject_Add, where ';' is CMake's list
# separator: an unescaped '90;100' would split into two arguments
# ('-D...STRING=90' plus stray '100') instead of one cache entry
# holding a two-element list. In the sed replacement below '\\;' emits '\;'.
NVSHMEM_ARCHS=$(tr ';' '\n' <<<"$ARCH" | sed -E 's/-(real|virtual)$//; s/[af]$//' | paste -sd';')
assert_patch_target cpp/tensorrt_llm/deep_ep/CMakeLists.txt \
    '-DCMAKE_CUDA_ARCHITECTURES:STRING=${DEEP_EP_CUDA_ARCHITECTURES}'
sed -i "s|-DCMAKE_CUDA_ARCHITECTURES:STRING=\${DEEP_EP_CUDA_ARCHITECTURES}|-DCMAKE_CUDA_ARCHITECTURES:STRING=${NVSHMEM_ARCHS//;/'\\;'}|" \
    cpp/tensorrt_llm/deep_ep/CMakeLists.txt

# Guard CUDA 13.5-only oversized shared-memory attribute in SM107 megakernel
# so CUDA 13.2 toolkits (e.g. cuda-dl-base:26.05-cuda13.2) compile cleanly.
python3 - <<'PY'
from pathlib import Path

p = Path(
    "tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/"
    "glm_5_2_nvfp4__sm_107__low_latency/csrc/glmMegakernel.cu"
)
if p.exists():
    src = p.read_text()
    old = (
        "        return static_cast<int>(cudaFuncSetAttribute("
        "glm52::glm52PlainLayerKernel, cudaFuncAttributeSharedMemoryMode,\n"
        "            cudaSharedMemoryModePreferOversizedSharedMemory));"
    )
    if "cudaFuncAttributeSharedMemoryMode" in src and "CUDART_VERSION" not in src:
        if old not in src:
            raise SystemExit(
                f"[ERROR] Expected patch target not found in {p} "
                "(did TRT-LLM upstream reformat it?)"
            )
        new = (
            "#if defined(CUDART_VERSION) && CUDART_VERSION >= 13050\n"
            + old
            + "\n#else\n"
            "        return static_cast<int>(cudaErrorNotSupported);\n"
            "#endif"
        )
        p.write_text(src.replace(old, new, 1))
PY

# Skip building/embedding TRT-LLM's bundled nccl-extensions (NCCL-EP v0.3.1).
# Its nccl_ep.cc enforces `#error "NCCL EP requires NCCL >= 2.31 headers
# (get 2.31.2 or newer)"`, while our base image ships NCCL 2.30.4 and root
# pyproject.toml pins `nvidia-nccl-cu13==2.30.7`. Embedding it would also
# shadow NeMo-RL's own `nccl-extensions` package in the `nccl` namespace.
assert_patch_target scripts/build_wheel.py \
    'build_nccl_extensions_enabled = has_sm90_or_newer(cuda_architectures)'
sed -i 's|build_nccl_extensions_enabled = has_sm90_or_newer(cuda_architectures)|build_nccl_extensions_enabled = False|' \
    scripts/build_wheel.py
JOBS="${TRTLLM_BUILD_JOBS:-64}"
NPROC=$(nproc 2>/dev/null || echo "$JOBS")
if (( JOBS > NPROC )); then
    JOBS=$NPROC
fi

# Build the wheel.
#   --job_count: parallel compile jobs (see JOBS above).
#   --nvrtc_dynamic_linking: required so the wheel links against the venv's
#                            libnvrtc-builtins lazily instead of statically.
echo "Building TensorRT-LLM wheel (arch=${ARCH}, jobs=${JOBS})..."

# Reset only the counters so the final report describes this build.
# `--zero-stats` keeps cached objects.
show_ccache_status "before TRT-LLM build"
ccache --zero-stats

# With NIXL enabled the build emits tensorrt_llm_transfer_agent_binding, which
# build_wheel.py imports to generate stubs. That module links torch but carries
# no rpath to it, so the import fails on "libc10.so: cannot open shared object
# file" and kills the build after the compile is already done. build_wheel.py
# copies the ambient environment for the stub step, so exporting torch's lib
# directory here is enough.
TORCH_LIB_DIR="$(python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
export LD_LIBRARY_PATH="${TORCH_LIB_DIR}:${LD_LIBRARY_PATH:-}"

# NGC-style base images (the Rubin TRT-LLM image among them) ship
# PIP_CONSTRAINT=/etc/pip/constraint.txt, pinning the exact versions baked into
# the image's own Python. build_wheel.py's setup_venv() shells out to real pip
# (`python3 -m pip install -r requirements-dev.txt`), which honours that file --
# and those versions are vendored into the image rather than published, so they
# are unreachable from any index. Concretely: the image pins
# `cuda-python==13.4.0`, which was never published to PyPI (this venv already
# has 13.4.1 from uv.lock), so `cuda-python>=13` -- otherwise satisfied
# -- becomes unresolvable. This venv is uv-managed and owes the base image's
# site-packages nothing, so drop the constraint for the build.
unset PIP_CONSTRAINT

# Keep full output for failure diagnostics, but stream only 5% Ninja milestones.
TRTLLM_BUILD_LOG=$(mktemp /tmp/trtllm-build.XXXXXX.log)
set +x
TRTLLM_BUILD_CMD=(
    python3 scripts/build_wheel.py
    -a "$ARCH"
    -G Ninja
    --clean
    --use_ccache
    --nvrtc_dynamic_linking
    --job_count "$JOBS"
    # PD disaggregation's cache transceiver: ENABLE_UCX builds the UCX wrapper
    # the engine dlopen()s, and it also gates find_package(NIXL) in
    # cpp/CMakeLists.txt, so NIXL rides along with it. With UCX off, every
    # non-MPI backend is compiled out and the engine aborts on the first KV
    # transfer.
    -D "ENABLE_UCX=ON"
    # Skip cpp/tests: they are not shipped in the wheel, so compiling them only
    # adds build time and exposes the build to test-only link failures (e.g.
    # tests/unit_tests/executor/ against the NIXL imported target).
    -D "BUILD_TESTS=OFF"
)
# NIXL is what cache_transceiver_backend=DEFAULT resolves to, and it is
# installed by docker/Dockerfile. Missing means the image is wrong, so fail here
# rather than shipping a wheel whose default KV transport aborts at runtime.
NIXL_ROOT_DIR="${NIXL_ROOT_DIR:-/opt/nvidia/nvda_nixl}"
if [[ ! -f "${NIXL_ROOT_DIR}/include/nixl.h" ]]; then
    echo "[ERROR] NIXL not found at ${NIXL_ROOT_DIR}. The image must install it" \
         "(see the NIXL_VERSION block in docker/Dockerfile), or point" \
         "NIXL_ROOT_DIR at an existing install." >&2
    exit 1
fi
TRTLLM_BUILD_CMD+=(--nixl_root "${NIXL_ROOT_DIR}")
set +e
NINJA_STATUS='NINJA_PROGRESS:%f:%t:%p:' \
    PYTHONUNBUFFERED=1 \
    "${TRTLLM_BUILD_CMD[@]}" 2>&1 \
    | tee "$TRTLLM_BUILD_LOG" \
    | filter_ninja_progress
TRTLLM_BUILD_STATUS=$?
set -e

if ((TRTLLM_BUILD_STATUS != 0)); then
    echo "[ERROR] Command failed with exit code ${TRTLLM_BUILD_STATUS}:" >&2
    printf '  ' >&2
    printf '%q ' "${TRTLLM_BUILD_CMD[@]}" >&2
    printf '\n' >&2
    if grep -q '^FAILED:' "$TRTLLM_BUILD_LOG"; then
        echo "[ERROR] Ninja failed command(s):" >&2
        # Ninja prints the full compiler/linker command immediately after FAILED.
        grep -A1 '^FAILED:' "$TRTLLM_BUILD_LOG" >&2
    fi
    echo "[ERROR] Last 200 lines of captured command output:" >&2
    tail -n 200 "$TRTLLM_BUILD_LOG" >&2
fi
rm -f "$TRTLLM_BUILD_LOG"
set -x

show_ccache_status "after TRT-LLM build"
if ((TRTLLM_BUILD_STATUS != 0)); then
    echo "[ERROR] TensorRT-LLM build failed with exit code ${TRTLLM_BUILD_STATUS}."
    exit "$TRTLLM_BUILD_STATUS"
fi
# CMake drops UCX and NIXL without an error when it cannot find them --
# find_package(ucx) only sets ENABLE_UCX=0, and find_package(NIXL) is not
# REQUIRED -- so a wheel missing both wrappers builds, gets cached and is
# reused, and only aborts at the first KV transfer. The guard above checks the
# inputs; check the wheel itself before it is cached.
python3 - "$BUILD_DIR"/build/tensorrt_llm-*.whl <<'PY'
import sys, zipfile
names = set(zipfile.ZipFile(sys.argv[1]).namelist())
libs = ("libtensorrt_llm_ucx_wrapper.so", "libtensorrt_llm_nixl_wrapper.so")
missing = [lib for lib in libs if f"tensorrt_llm/libs/{lib}" not in names]
if missing:
    sys.exit(
        f"[ERROR] {sys.argv[1]} is missing {missing}; "
        "UCX/NIXL were not found at cmake time"
    )
PY

echo "Copying TensorRT-LLM wheel to ${WHEEL_OUTPUT_DIR}..."
cp "$BUILD_DIR"/build/tensorrt_llm-*.whl "$WHEEL_OUTPUT_DIR/"

# Remove source tree and build artifacts to reclaim disk space.
echo "Cleaning up TensorRT-LLM source and build artifacts..."
rm -rf "$BUILD_DIR"

echo "Build completed successfully!"
echo "TRT-LLM wheel copied to: ${WHEEL_OUTPUT_DIR}"
