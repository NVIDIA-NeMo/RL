# syntax=docker/dockerfile:1
# Usage:
#   Self-contained build (default: builds from main):
#     docker buildx build -f docker/Dockerfile --tag <registry>/nemo-rl:latest --push .
#
#   Self-contained build (specific git ref):
#     docker buildx build -f docker/Dockerfile --build-arg NRL_GIT_REF=r0.6.0 --tag <registry>/nemo-rl:r0.6.0 --push .
#
#   Self-contained build (remote NeMo RL source; no need for a local clone of NeMo RL):
#     docker buildx build -f docker/Dockerfile --build-arg NRL_GIT_REF=r0.6.0 --tag <registry>/nemo-rl:r0.6.0 --push https://github.com/NVIDIA-NeMo/RL.git
#
#   Local NeMo RL source override:
#     docker buildx build --build-context nemo-rl=. -f docker/Dockerfile --tag <registry>/nemo-rl:latest --push .
#
#   Custom setup:
#     docker buildx build --build-context custom-setup=my-setup-dir/ --build-arg CUSTOM_SETUP_FNAME=my_script.sh -f docker/Dockerfile ...
#
#   To skip custom setup:
#     docker buildx build --build-arg CUSTOM_SETUP_FNAME= -f docker/Dockerfile ...
#
# Optional build args to skip vLLM or SGLang dependencies:
#   --build-arg SKIP_VLLM_BUILD=1    # Skip vLLM dependencies
#   --build-arg SKIP_SGLANG_BUILD=1  # Skip SGLang dependencies
#   --build-arg SKIP_TRTLLM_BUILD=1  # Skip TRT-LLM dependencies
# Optional etcd and nats-server binaries for Dynamo serving
# (policy.generation.dynamo=true; ai-dynamo itself ships in the vLLM venvs):
#   --build-arg BUILD_DYNAMO=1
# Optional: drop the uv cache from the image (smaller, but no offline `uv run --extra`):
#   --build-arg STRIP_UV_CACHE=1
# Optional: install packages over the locked ones in the worker venvs that carry the vllm extra:
#   --build-arg VLLM_VENV_PACKAGE_OVERRIDES=torch==2.15.0+cu134,torchvision==0.29.2+cu134,torchaudio==2.11.1+cu134

ARG BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.10-cuda13.4-devel-ubuntu24.04
# Global so every stage's uv cache mount id (BASE_IMAGE-UV_VERSION-HYBRID_EP_MULTINODE)
# can redeclare it bare and stay in sync -- a single-node-built DeepEP wheel is not
# safe to reuse for a multi-node build, so this must be part of the cache identity,
# not just a fixed hermetic-stage ENV.
ARG HYBRID_EP_MULTINODE=1
# Unprivileged runtime identity (for example the NeMo CI agent workloads) that owns the shared
# uv cache and the prebuilt venvs. The image still runs as root by default.
ARG RUNTIME_UID=65532
ARG RUNTIME_GID=65532
# Set to any non-empty value to delete the materialized uv cache from the final image
# after every uv-writing layer, trading the RUNTIME_UID's offline `uv run --extra
# <backend>` capability (see UV_CACHE_DIR below) for a smaller image. The BuildKit
# cache mount that backs the materialized copy is unaffected either way -- this only
# controls what ends up in the committed layers. Off by default (main/nightly keep the
# cache); size-sensitive builds (e.g. nemotron) opt in with --build-arg STRIP_UV_CACHE=1.
ARG STRIP_UV_CACHE
FROM scratch AS nemo-rl
ARG NRL_GIT_REF=main
ADD --keep-git-dir=true https://github.com/NVIDIA-NeMo/RL.git#${NRL_GIT_REF} /

# Empty default; CI overrides with --build-context to inject pre-compiled wheels
FROM scratch AS uv-cache-seed

# Empty default; CI overrides with --build-context to restore custom TRT-LLM
# wheels across builds. Normal downloads use the shared uv cache.
FROM scratch AS trtllm-wheel-cache-seed

# Empty default; CI overrides with --build-context to restore the TRT-LLM
# compiler cache from a registry image.
FROM scratch AS trtllm-ccache-seed

# Empty defaults for incremental cache export. CI overrides these contexts
# with the current cache images when appending a delta layer, and leaves them
# empty when periodically compacting the cache into a full snapshot.
FROM scratch AS trtllm-wheel-cache-output-base
FROM scratch AS trtllm-ccache-output-base
FROM scratch AS uv-cache-output-base

# Default custom-setup stage: installs apptainer.
# Override with: --build-context custom-setup=<your-dir>
FROM scratch AS custom-setup
COPY docker/install_apptainer.sh /

# Shared helper for the uv cache mount's materialize/sync-back/strip dance
# (docker/uv_cache_mount.sh), bind-mounted into every uv-writing RUN below so
# the logic lives in one place instead of being pasted into each RUN body.
FROM scratch AS uv-cache-helper
COPY docker/uv_cache_mount.sh /

FROM ${BASE_IMAGE} AS base
# An environment variable to indicate that we are in a container.
ENV NRL_CONTAINER=1

# It is more convenient for users to run as root
USER root
# The Open MPI in the CUDA 13.4 base image refuses to spawn processes as root without these.
# TensorRT-LLM spawns its engine workers through MPI.
ENV PRTE_ALLOW_RUN_AS_ROOT=1
ENV PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1

RUN <<"EOF" bash -exu -o pipefail
export DEBIAN_FRONTEND=noninteractive
export TZ=America/Los_Angeles

apt-get update
apt-get install -y --no-install-recommends \
    jq \
    curl \
    git \
    rsync \
    wget \
    less \
    vim \
    ccache \
    pkg-config \
    protobuf-compiler \
    libzmq3-dev \

# Nsight: install a pinned release from NVIDIA's devtools apt repo instead of
# the CUDA base image's bundled copy, which is built against an outdated Go
# toolchain with known CVEs. Also remove that bundled copy outright, and pin
# an exact version + signed-by keyring instead of the previous unpinned
# install with a mismatched (CUDA repo) apt-key. Same fix as
# NVIDIA-NeMo/Gym#3739 and NVIDIA-NeMo/Megatron-Bridge#6128.
apt install -y --no-install-recommends gnupg
rm -rf /usr/local/cuda*/NsightSystems-cli-* /opt/nvidia/nsight-systems*
apt-get remove --purge -y --allow-change-held-packages 'nsight-systems*' || true
NSYS_VERSION="2026.5.1.161-265138896106v0"
NSYS_RELEASE=$(echo "${NSYS_VERSION}" | cut -d. -f1-3)
NSYS_REPO="https://developer.download.nvidia.com/devtools/repos/ubuntu$(source /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)/$(dpkg --print-architecture)"
curl -fsSL "${NSYS_REPO}/nvidia.pub" -o /usr/share/keyrings/nvidia-devtools.asc
echo "deb [signed-by=/usr/share/keyrings/nvidia-devtools.asc] ${NSYS_REPO}/ /" \
    | tee /etc/apt/sources.list.d/nvidia-devtools.list
apt update
apt install -y --no-install-recommends "nsight-systems-cli-${NSYS_RELEASE}=${NSYS_VERSION}"
# Remove EFA metrics plugins bundled with a vulnerable Go toolchain.
# Match NVIDIA-NeMo/Automodel#4172 for both supported architectures.
rm -rf "/opt/nvidia/nsight-systems-cli/${NSYS_RELEASE}/target-linux-x64/plugins/efa_metrics" \
    "/opt/nvidia/nsight-systems-cli/${NSYS_RELEASE}/target-linux-sbsa-armv8/plugins/efa_metrics"
rm -f /etc/apt/sources.list.d/nvidia-devtools.list /usr/share/keyrings/nvidia-devtools.asc

# To fix CVE-2025-68973
apt install -y --only-upgrade gnupg

# Upgrade rsync to address security vulnerabilities
apt-get install -y --only-upgrade rsync

# Upgrade openssl and libssl3t64 to address security vulnerabilities. --only-upgrade never
# installs a package that is not already present, but a newer version can still declare new
# dependencies, so simulate first and fail the build if apt would install or remove anything
# other than these two packages.
if apt-get install -s --only-upgrade --no-install-recommends openssl libssl3t64 \
    | grep -E '^(Inst|Remv) ' | grep -vE '^Inst (openssl|libssl3t64) '; then
    echo "[ERROR] upgrading openssl/libssl3t64 would change additional packages" >&2
    exit 1
fi
apt-get install -y --only-upgrade --no-install-recommends openssl libssl3t64

# Remove ffmpeg (from base image) to reduce attack surface
apt-get remove -y --purge ffmpeg || true
apt-get autoremove -y

apt-get clean
rm -rf /var/lib/apt/lists/*
EOF

# Grafana Alloy (Apache-2.0), started by ray.sub when LOKI_PUSH_URL is set.
COPY --from=grafana/alloy:v1.18.0 /bin/alloy /usr/local/bin/alloy

# CMake (for CUDA extension builds: transformer-engine, mamba-ssm, etc.)
RUN GITHUB_ARTIFACTORY=github.com \
    && CMAKE_VERSION=4.0.3 \
    && ARCH=$(uname -m) \
    && CMAKE_INSTALLER="cmake-${CMAKE_VERSION}-linux-${ARCH}" \
    && curl --retry 3 --retry-delay 2 -fsSL -o "${CMAKE_INSTALLER}.tar.gz" \
        "https://${GITHUB_ARTIFACTORY}/Kitware/CMake/releases/download/v${CMAKE_VERSION}/${CMAKE_INSTALLER}.tar.gz" \
    && tar -xzf "${CMAKE_INSTALLER}.tar.gz" \
    && cp -r "${CMAKE_INSTALLER}/bin/"* /usr/local/bin/ \
    && cp -r "${CMAKE_INSTALLER}/share/"* /usr/local/share/ \
    && rm -rf "${CMAKE_INSTALLER}" "${CMAKE_INSTALLER}.tar.gz"

# Rust toolchain for setuptools-rust extensions in SGLang.
ENV PATH="/root/.cargo/bin:$PATH"
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
    && rustc --version \
    && cargo --version

# Install uv and python outside /root so an unprivileged runtime UID (for example
# 65532) can execute them: /root is not traversable by other users, and the project
# venv's python is a symlink into uv's managed-Python directory.
ARG UV_VERSION=0.13.6
ARG PYTHON_VERSION=3.13.14
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
# One uv cache for the build and for every runtime identity. It holds every wheel the venvs are
# hardlinked from, so `uv run --extra <backend>` can install an extra offline. It lives outside
# /root for the same reason as uv itself, and the layers that fill it hand it to RUNTIME_UID.
ENV UV_CACHE_DIR=/opt/nemo_rl_cache/uv
RUN curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh \
        | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh && \
    uv python install ${PYTHON_VERSION} && \
    find /opt/uv/python -path "*/pip/_vendor/distlib/*.exe" -delete

# Disable usage stats by default for users who are sensitive to sharing usage.
# Users are encouraged to enable if the wish.
ENV RAY_USAGE_STATS_ENABLED=0
# After ray>=2.47, this feature is enabled by default which creates uv venvs for any py_executable starting with `uv run`.
# There is severe contention and performance issues with this enabled considering our dependencies are so large and occasionally
# need to be compiled, so NeMo RL has an implementation in nemo_rl/utils/venv.py that does it once per node as opposed to once per task.
ENV RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
# Set once here: `hermetic` and `release` both derive from `base`, so they inherit it.
# The worker-venv prefetch in the hermetic stage reads it -- do not re-declare it in a
# later stage, or the value the prefetch uses and the value the image ships can drift.
ENV NEMO_RL_VENV_DIR=/opt/ray_venvs
ENV NEMO_GYM_VENV_DIR=/opt/gym_venvs


FROM base AS hermetic

WORKDIR /opt/nemo-rl

# Keep TE source builds bounded to the GPUs supported by this image. TE otherwise
# compiles six CUDA architectures on CUDA 13. The build knobs remain overridable.
ARG MAX_JOBS
ARG NVTE_BUILD_MAX_JOBS=8
ARG NVTE_BUILD_THREADS_PER_JOB=2
ARG NVTE_CUDA_ARCHS=90;100
ARG NVTE_FRAMEWORK=pytorch
# TE 2.18 enables its experimental NCCL-EP backend by default on Hopper and
# newer GPUs. Current recipes use Megatron Core's standard token dispatcher,
# so retain the existing capability set and avoid requiring matching system
# NCCL-EP headers. Custom NCCL-EP experiments can opt in explicitly with
# ``--build-arg NVTE_WITH_NCCL_EP=1``.
ARG NVTE_WITH_NCCL_EP=0
# Only use for custom vllm installs. Learn more at https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/use-custom-vllm.md
ARG BUILD_CUSTOM_VLLM
ARG BUILD_CUSTOM_VLLM_URL
ARG BUILD_CUSTOM_VLLM_REF
ARG BUILD_CUSTOM_VLLM_PRECOMPILED_WHEEL_LOCATION
# Only use for custom flashinfer installs.
ARG BUILD_CUSTOM_FLASHINFER
ARG BUILD_CUSTOM_FLASHINFER_URL
ARG BUILD_CUSTOM_FLASHINFER_REF

# Skip building vLLM, SGLang, or TRT-LLM dependencies (set to any non-empty value to skip)
ARG SKIP_VLLM_BUILD
ARG SKIP_SGLANG_BUILD
ARG SKIP_TRTLLM_BUILD
ARG BASE_IMAGE
ARG UV_VERSION
ARG HYBRID_EP_MULTINODE
ARG TARGETARCH
ARG TRTLLM_CCACHE_MAXSIZE=20G
ARG TRTLLM_BUILD_JOBS=24
ARG RUNTIME_UID
ARG RUNTIME_GID
ARG STRIP_UV_CACHE
ENV UV_PROJECT_ENVIRONMENT=/opt/nemo_rl_venv
ENV UV_LINK_MODE=copy

# Ensure DeepEP is built for H100 and B200 (also mcore inference unified memory API now invokes a torch API that requires these to be set)
ENV TORCH_CUDA_ARCH_LIST="9.0 10.0"

# Build HybridEP with inter-node transport support. Derived from the ARG (not
# hardcoded) so a non-default --build-arg HYBRID_EP_MULTINODE=0 is reflected
# consistently in this stage's cache mount IDs and in uv-cache-export's --
# an ENV literal here would silently override the ARG for ${...} expansion
# in this stage and its descendants, while uv-cache-export (FROM base, no
# such ENV) would expand the real ARG value, desyncing the two cache IDs.
ENV HYBRID_EP_MULTINODE=${HYBRID_EP_MULTINODE}

# Ensure HybridEP/DeepEP JIT compilation can find nvcc at runtime
ENV CUDA_HOME=/usr/local/cuda

## CUDA 13 moved standard library headers under include/cccl; expose that path so
## builds that include <cuda/std/...> (e.g., deep_ep) can find them.
ENV CPLUS_INCLUDE_PATH=/usr/local/cuda/include/cccl

# Point TE at the pip-installed cuDNN instead of the system one.
# The container's system cuDNN may differ from what pip installed; TE prioritizes
# system libraries by default, causing a version mismatch crash at runtime.
# CUDNN_HOME makes TE's Python code find the pip version first; LD_LIBRARY_PATH
# makes the dynamic linker resolve cuDNN sub-libraries from pip when loading
# libtransformer_engine.so.
# Verify with: python -c "import transformer_engine.pytorch as te; print(te.get_cudnn_version())"
ENV CUDNN_HOME=/opt/nemo_rl_venv/lib/python3.13/site-packages/nvidia/cudnn
ENV CUDNN_PATH=/opt/nemo_rl_venv/lib/python3.13/site-packages/nvidia/cudnn
# TileLang's $ORIGIN-relative RUNPATH breaks when uv installs worker venvs in
# symlink mode: libtvm_compiler.so resolves into TileLang's cache directory and
# cannot find libz3.so in Z3's separate cache directory.
# TODO: Remove this workaround once the upstream issue is resolved.
# See https://github.com/tile-ai/tilelang/issues/3075
ENV LD_LIBRARY_PATH="/opt/nemo_rl_venv/lib/python3.13/site-packages/z3/lib:/opt/nemo_rl_venv/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}"

# First copy only the dependency files
COPY --from=nemo-rl pyproject.toml uv.lock ./
# Copy in the top level __init__.py/package_info.py since build-custom-vllm.sh needs the nemo_rl package to exist.
# transformers_compat.py comes along because __init__.py imports it, and setuptools imports the
# package to resolve the dynamic version whenever `uv lock --check` below has to build root metadata.
COPY --from=nemo-rl nemo_rl/__init__.py nemo_rl/package_info.py nemo_rl/transformers_compat.py ./nemo_rl/
# The single source of truth for which extras each Ray actor's venv needs. Run as a
# script by the prefetch below; imported by nemo_rl.distributed.ray_actor_environment_registry
# at runtime. Kept dependency-free so it can be copied in without the rest of the source.
COPY --from=nemo-rl nemo_rl/distributed/actor_environments.py ./nemo_rl/distributed/
COPY --from=nemo-rl tools/build-custom-vllm.sh ./tools/build-custom-vllm.sh
COPY --from=nemo-rl tools/build-custom-flashinfer.sh ./tools/build-custom-flashinfer.sh
COPY --from=nemo-rl docker/prune_setuptools_cache.sh /usr/local/libexec/prune_setuptools_cache.sh
COPY --from=nemo-rl docker/install_mooncake.sh /usr/local/libexec/install_mooncake.sh
# Part of this recipe, not of the selected source: an older NRL_GIT_REF has no such script.
COPY docker/prune_uv_cache.py /usr/local/bin/prune_uv_cache.py
COPY --from=nemo-rl --link research/ ./research/
COPY --from=nemo-rl --link \
    --exclude=TensorRT-LLM-workspace \
    --exclude=TensorRT-LLM-workspace/** \
    3rdparty/ ./3rdparty/

RUN --mount=type=ssh \
    --mount=from=uv-cache-helper,src=/,dst=/tmp/uv-cache-helper \
    --mount=type=cache,id=uv-cache-${TARGETARCH}-${BASE_IMAGE}-${UV_VERSION}-${HYBRID_EP_MULTINODE},from=uv-cache-seed,source=.,target=/root/.uv-cache-store,sharing=locked <<"EOF" bash -exu
# /root/.uv-cache-store is a BuildKit cache mount: durable across builds on
# this id (seeded from the :uv-cache registry image on first-ever use), but
# never part of this or any layer's diff by construction. uv's installs below
# use UV_LINK_MODE=hardlink, which needs the cache and the venvs on the SAME
# filesystem -- hardlinks silently fall back to full copies across a mount
# boundary. So materialize a plain working copy at UV_CACHE_DIR for this RUN
# (hardlinking stays exactly as before), and sync it back on exit so new
# downloads persist for the next build. This is the first uv-writing RUN in
# the stage, so it force-copies the whole store in and prunes on sync-back
# (see docker/uv_cache_mount.sh). Every later RUN in this stage that also
# invokes uv (TRT-LLM build, worker-venv prefetch phase 2,
# Gym prefetch) sources the same helper but only tops up what it adds,
# instead of re-shipping the whole store again in its own layer.
# Whether the materialized copy also ships in the final image (for the
# RUNTIME_UID's offline `uv run --extra <backend>`, see base) or is stripped
# back out is controlled by STRIP_UV_CACHE below.
source /tmp/uv-cache-helper/uv_cache_mount.sh
uv_cache_restore force
trap 'uv_cache_persist prune' EXIT

uv venv --seed
# Drop what the restored cache carried in that uv.lock no longer pins -- versions from
# older locks, which neither the seed export's `uv cache prune --ci` (it keeps every
# source-built version) nor the durable cache mount ever evict (see
# docker/prune_uv_cache.py). It runs before any sync, so it only ever judges restored
# content: build-isolation deps the syncs below resolve outside uv.lock (setuptools, a
# build-time torch, ...) are kept. It runs in this RUN because deleting files in a later
# layer only hides them, and the image would still ship every byte; and the
# `uv_cache_persist prune` trap above mirrors the result back into the cache mount.
du -sh "${UV_CACHE_DIR}"
"${UV_PROJECT_ENVIRONMENT}/bin/python" /usr/local/bin/prune_uv_cache.py --lock uv.lock --cache-dir "${UV_CACHE_DIR}"
du -sh "${UV_CACHE_DIR}"
# The custom build scripts will alter the pyproject.toml and uv.lock
if [[ -n "${BUILD_CUSTOM_VLLM:-}" ]]; then
    UV_LINK_MODE=hardlink bash tools/build-custom-vllm.sh ${BUILD_CUSTOM_VLLM_URL:-} ${BUILD_CUSTOM_VLLM_REF:-} ${BUILD_CUSTOM_VLLM_PRECOMPILED_WHEEL_LOCATION:-}
    source 3rdparty/vllm/nemo-rl.env
fi
if [[ -n "${BUILD_CUSTOM_FLASHINFER:-}" ]]; then
    bash tools/build-custom-flashinfer.sh ${BUILD_CUSTOM_FLASHINFER_URL:-} ${BUILD_CUSTOM_FLASHINFER_REF:-}
fi
# The TRT-LLM workspace is copied later. --frozen consumes the committed lock
# without evaluating that absent local source; the late layer runs uv lock
# --check with the complete workspace before starting the TRT-LLM build.

# Sync each training + inference backend one at a time (since they may conflict)
# to warm the uv cache, then at the end just sync the default dependencies.
# Do everything in one layer to prevent large layers.

apt-get update
# DeepEP's multinode link needs the exact filename libnvidia-ml.so.1; the CUDA base
# only ships stubs/libnvidia-ml.so. Purged again after the syncs below.
apt-get install -y --no-install-recommends libnvidia-ml-dev
# Everything is hardlinked against the uv cache; this layer holds exactly one real copy of every wheel.
UV_LINK_MODE=hardlink uv sync --frozen --no-install-project
if [[ -z "${SKIP_VLLM_BUILD:-}" ]]; then
    UV_LINK_MODE=hardlink uv sync --frozen --extra vllm --no-install-project
fi
if [[ -z "${SKIP_SGLANG_BUILD:-}" ]]; then
    UV_LINK_MODE=hardlink uv sync --frozen --extra sglang --no-install-project
fi
UV_LINK_MODE=hardlink uv sync --frozen --extra mcore --no-install-project
UV_LINK_MODE=hardlink uv sync --frozen --extra automodel --no-install-project
UV_LINK_MODE=hardlink uv sync --frozen --extra modelopt --no-install-project
UV_LINK_MODE=hardlink uv sync --frozen --all-groups --no-install-project

# Worker-venv prefetch, phase 1: third-party packages only.
#
# Each Ray actor runs in its own venv under NEMO_RL_VENV_DIR. Build them HERE, in the same
# layer as the uv cache above, because a hardlink into an already-finished layer makes
# overlayfs copy the file up -- so building them later would trade ~1.5M symlinks for
# gigabytes of duplicated wheels. Built here, the N venvs cost directory entries and share
# one copy of every wheel with the cache.
#
# Why not just run nemo_rl/utils/prefetch_venvs.py, which already knows how to build these?
# Because it installs the nemo_rl project into each venv, and the source tree does not exist
# yet -- this layer has only pyproject.toml, uv.lock and a couple of standalone files (see
# the COPY above). The source arrives much later, in the release stage, deliberately: copying
# it earlier would make every source edit invalidate this hour-long dependency build.
# So the work is split. Here we do the expensive, cacheable half: every third-party package,
# hardlinked, with --no-install-project so nemo_rl itself is left out. prefetch_venvs.py then
# runs in the release stage and does the cheap half -- the editable nemo_rl install (a .pth
# file) plus the python-<ClassName> wrapper scripts. Same venvs, finished in two places.
#
# nemo_rl/distributed/actor_environments.py is the single source of truth for which extras
# each actor needs; the runtime registry imports the same dict. It is run as a script rather
# than imported, because importing it would execute nemo_rl/__init__.py, which does real work
# (fingerprint check, sys.path setup) that cannot run in this layer.
SKIP_EXTRAS=""
if [[ -n "${SKIP_VLLM_BUILD:-}" ]]; then
    SKIP_EXTRAS="$SKIP_EXTRAS vllm"
fi
if [[ -n "${SKIP_SGLANG_BUILD:-}" ]]; then
    SKIP_EXTRAS="$SKIP_EXTRAS sglang"
fi
if [[ -n "${SKIP_TRTLLM_BUILD:-}" ]]; then
    SKIP_EXTRAS="$SKIP_EXTRAS trtllm"
fi
# Write the list once, in a plain redirect so `set -e` catches a failure here
# instead of silently prefetching nothing.
"${UV_PROJECT_ENVIRONMENT}/bin/python" nemo_rl/distributed/actor_environments.py all $SKIP_EXTRAS \
    > /opt/actor_venvs.tsv
test -s /opt/actor_venvs.tsv
while IFS=$'\t' read -r venv_name stage extras; do
    if [[ "$stage" == "trtllm" ]]; then
        # tensorrt_llm does not exist yet; warm the base and finish in the TRT-LLM layer.
        extras=""
    fi
    venv_path="${NEMO_RL_VENV_DIR}/${venv_name}"
    uv venv --allow-existing "$venv_path"
    UV_PROJECT_ENVIRONMENT="$venv_path" UV_LINK_MODE=hardlink uv sync --frozen $extras --no-install-project
done < /opt/actor_venvs.tsv

# Patch Mooncake libraries in the layer that creates the cache and venvs.
bash /usr/local/libexec/install_mooncake.sh "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}" "${UV_CACHE_DIR}"

apt-get purge -y libnvidia-ml-dev
apt-get autoremove -y
rm -rf /var/lib/apt/lists/*

# Remove the aiohttp in this uv cache dir to fully address CVE GHSA-mqqc-3gqh-h2x8
# Ray bundles an older aiohttp and yarl; remove both so the installed aiohttp
# uses a compatible yarl instead of Ray's bundled copy.
find "${UV_CACHE_DIR}" -type d \
    \( -path "*ray/_private/runtime_env/agent/thirdparty_files/aiohttp*" \
       -o -path "*ray/_private/runtime_env/agent/thirdparty_files/yarl*" \) -exec rm -rf {} +

# Remove setuptools < 80.10.2 from the uv cache. Megatron-Bridge's [build-system] requires
# setuptools<80, and [tool.uv] override-dependencies does not apply to isolated build
# environments, so its build caches setuptools 79.x. That release vendors wheel 0.45.1 and
# jaraco.context 5.3.0 (flagged CVEs); 80.10.2+ vendors wheel 0.46.3 and jaraco.context 6.1.0.
# No venv uses the old copy (every venv resolves setuptools from uv.lock), so it is only
# cache residue. The wheels-v6 index entries are removed too so uv has no dangling pointer
# and simply re-downloads if it ever needs that version.
bash /usr/local/libexec/prune_setuptools_cache.sh "${UV_CACHE_DIR}"

# Hand the cache and the venvs built from it to the runtime UID in the layer that creates
# them. The venvs are hardlinked against the cache, so each inode changes owner once and
# nothing is copied. A later layer could not do this without copying every file up, so this
# stays unconditional even when STRIP_UV_CACHE is set -- the cache still exists at this
# point (the trap above deletes it only on EXIT, after this chown has already run), and
# skipping it here would force the final ownership sweep to copy up the whole venv instead.
chown -R "${RUNTIME_UID}:${RUNTIME_GID}" "${UV_CACHE_DIR}" "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}"
EOF

# Keep the frequently changing TRT-LLM build inputs after the other backend
# warmups so TRT-only changes can reuse expensive wheels such as Transformer
# Engine from the preceding layer.
COPY --from=nemo-rl tools/build-custom-trtllm.sh ./tools/build-custom-trtllm.sh
COPY --from=nemo-rl --link 3rdparty/TensorRT-LLM-workspace/ ./3rdparty/TensorRT-LLM-workspace/

# NIXL is only consumed by the TRT-LLM wheel build below, so it is built inside
# that block rather than in `base`. Keep in sync with the pinned TRT-LLM ref's
# docker/common/install_nixl.sh; re-check on every [tool.trtllm].ref bump.
#
# Declared here rather than with the other ARGs: BuildKit puts ARG and ENV into
# the environment of every later RUN, so declaring it above the dependency RUN
# would make a NIXL bump bust that hour-long layer for every image, including
# SKIP_TRTLLM_BUILD=1 ones.
ARG NIXL_VERSION=v1.4.0
# The NGC base image sets ENV NIXL_VERSION=1.0.1, and an ARG only changes the
# build-time environment. Re-export so the image -- and _backend.py's wheel
# cache key, since build_wheel.py bundles NIXL into the wheel -- see the
# version actually built here.
ENV NIXL_VERSION=${NIXL_VERSION}

RUN --mount=type=ssh \
    --mount=type=bind,from=trtllm-ccache-seed,source=.,target=/tmp/trtllm-ccache-seed \
    --mount=type=cache,id=trtllm-wheel-cache-${TARGETARCH}-${BASE_IMAGE},from=trtllm-wheel-cache-seed,source=.,target=/root/.cache/trtllm-wheels,sharing=locked \
    --mount=type=cache,id=trtllm-ccache-${TARGETARCH}-${BASE_IMAGE},target=/root/.cache/ccache,sharing=locked \
    --mount=from=uv-cache-helper,src=/,dst=/tmp/uv-cache-helper \
    --mount=type=cache,id=uv-cache-${TARGETARCH}-${BASE_IMAGE}-${UV_VERSION}-${HYBRID_EP_MULTINODE},from=uv-cache-seed,source=.,target=/root/.uv-cache-store,sharing=locked <<"EOF" bash -exu
# Same materialize/sync-back/strip dance as the dependency-install RUN above,
# repeated here because a BuildKit cache mount only applies to the RUN
# instruction it's declared on -- this RUN's own uv sync calls below need the
# plain, same-filesystem UV_CACHE_DIR too. UV_CACHE_DIR already exists from
# that layer, so this only tops it up if STRIP_UV_CACHE removed it there.
source /tmp/uv-cache-helper/uv_cache_mount.sh
uv_cache_restore
trap 'uv_cache_persist' EXIT

# Lock/pyproject consistency is verified LATE here, for the whole image. The
# dependency syncs above run --frozen (read-only on uv.lock: they neither update
# nor validate it), so this uv lock --check is the ONLY place a stale lock is
# caught. It can't move earlier: it needs the full workspace, but the tensorrt-llm
# path-source member isn't copied until the COPY just above (kept late so a
# TRT-LLM ref bump doesn't bust the cached TE/backend build).
# WARNING: removing this check (or this layer) without also reverting --frozen
# above would let an out-of-date lock ship silently. Keep it before the SKIP exit.
uv lock --check

if [[ -n "${SKIP_TRTLLM_BUILD:-}" ]]; then
    echo "SKIP_TRTLLM_BUILD is set; skipping the isolated TRT-LLM build"
    exit 0
fi

# KV cache transceiver (TRT-LLM prefill/decode disaggregation).
#
# TensorRT-LLM compiles every non-MPI cache-transceiver backend out of the wheel
# unless it is built against UCX, and the NIXL backend additionally needs NIXL
# headers/libs at cmake time (cpp/CMakeLists.txt only runs find_package(NIXL)
# inside its ENABLE_UCX block). backend=DEFAULT resolves to NIXL, so an image
# without NIXL can only serve an explicit backend=UCX.
#
# Built here rather than in `base` so SKIP_TRTLLM_BUILD images don't pay for it:
# nothing outside the wheel build below consumes NIXL, and build_wheel.py
# vendors both UCX and NIXL into the wheel with $ORIGIN rpaths, so the runtime
# image needs neither on LD_LIBRARY_PATH.
#
# UCX itself ships in the NGC base image under /usr/local/ucx, but cmake's
# find_package(ucx) does not search that prefix on its own -- hence ucx_ROOT.
# libzmq (apt-installed in `base`) is the UCX wrapper's control plane: a hard
# cmake requirement to build, and a runtime dependency on every node that runs
# an engine, since the wrapper is dlopen()ed on the first KV transfer.
export ucx_ROOT=/usr/local/ucx
export LD_LIBRARY_PATH="/usr/local/ucx/lib:${LD_LIBRARY_PATH:-}"

if [[ ! -d /usr/local/ucx/lib/cmake/ucx ]]; then
    echo "UCX missing from the base image; NIXL's UCX plugin cannot build" >&2
    exit 1
fi

(
# NIXL builds with meson/ninja and links Python bindings against pybind11. Like
# the other from-source builds in this repo (tools/build-custom-flashinfer.sh,
# tools/build-custom-vllm.sh), the build-time Python deps go into a uv venv
# rather than the system interpreter -- and this one is thrown away in the same
# layer, so nothing survives into the runtime environment.
uv venv /tmp/nixl-build-venv
uv pip install --python /tmp/nixl-build-venv/bin/python meson ninja pybind11 setuptools
export PATH="/tmp/nixl-build-venv/bin:${PATH}"

GDS_PATH=/usr/local/cuda/targets/x86_64-linux
if [[ "$(uname -m)" != "x86_64" ]]; then
    GDS_PATH=/usr/local/cuda/targets/sbsa-linux
fi
# NIXL links against the CUDA driver stub, which does not live on the default
# loader path inside the build container.
CUDA_SO=$(find /usr/local -name libcuda.so.1 | head -n1)
if [[ -z "${CUDA_SO}" ]]; then
    echo "libcuda.so.1 not found under /usr/local; NIXL cannot link against the CUDA driver" >&2
    exit 1
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:$(dirname "${CUDA_SO}")"

cd /tmp
git clone --depth 1 -b "${NIXL_VERSION}" https://github.com/ai-dynamo/nixl.git
cd nixl
meson setup builddir \
    -Ducx_path=/usr/local/ucx \
    -Dcudapath_lib=/usr/local/cuda/lib64 \
    -Dcudapath_inc=/usr/local/cuda/include \
    -Dgds_path="${GDS_PATH}" \
    -Dinstall_headers=true \
    -Ddisable_plugins=POSIX \
    -Dbuild_tests=false \
    -Dbuild_examples=false \
    --buildtype=release
cd builddir && ninja install
cd /tmp && rm -rf /tmp/nixl /tmp/nixl-build-venv
)

test -f /opt/nvidia/nvda_nixl/include/nixl.h
# ldconfig rather than ENV: this runs inside a conditional block, so the arch
# dir is discovered rather than hardcoded, and SKIP_TRTLLM_BUILD images get
# neither the libraries nor the loader entry.
NIXL_LIB=$(dirname "$(find /opt/nvidia/nvda_nixl -name libnixl.so -print -quit)")
printf '%s\n' "${NIXL_LIB}" "${NIXL_LIB}/plugins" > /etc/ld.so.conf.d/nixl.conf
ldconfig

# These settings are build-only and intentionally do not persist in the final
# NeMo-RL image. COMPILERCHECK=content is robust to compiler timestamp changes
# between ephemeral CI runners.
export CCACHE_DIR=/root/.cache/ccache
export CCACHE_COMPILERCHECK=content
export CCACHE_COMPRESS=true
export CCACHE_MAXSIZE="${TRTLLM_CCACHE_MAXSIZE}"

# Cache entries are content-addressed, so keep newer builder-local entries when
# merging the registry seed.
rsync -a --ignore-existing /tmp/trtllm-ccache-seed/ "${CCACHE_DIR}/"

# uv uses the shared image cache. Only the custom wheel needs a cache mount
# because uv can miss no-build-isolation wheels across build environments.
# The mount is builder-local scratch: it is not part of this layer, so a later
# stage cannot rely on it -- when this RUN is served from the BuildKit layer
# cache the mount stays empty. The build below therefore also mirrors the
# current content-addressed wheel into /opt/trtllm_wheels, which IS part of this
# layer; the release stage and runtime `uv run --extra trtllm` read it from there.
echo "TRT-LLM cache state before build:"
du -sh "${UV_CACHE_DIR}" /root/.cache/trtllm-wheels

TRTLLM_SYNC_LOG=$(mktemp /tmp/trtllm-sync.XXXXXX.log)
set +e
# Build TRT-LLM into a throwaway venv instead of the main one:
# the main venv is fully hardlinked from the dependency layer,
# and churning it here would copy files up into this layer.
# The throwaway venv must be symlink-mode: hardlinks to files in the dependency layer's uv
# cache make overlayfs copy them up into this layer, and the copies outlive the rm -rf below.
# TRTLLM_WHEEL_CACHE_MIRROR_DIR keeps a copy of the wheel in this image layer.
# CI creates a fresh buildx builder for every job, so the cache mount above only
# lives for the duration of one build: when a later build reuses this layer from
# the registry cache and re-executes the release stage (any NeMo-RL source
# change does that), the mount is empty there. The release stage reads the
# wheel from this mirror instead of failing on TRTLLM_REQUIRE_CACHED_WHEEL.
TRTLLM_WHEEL_CACHE_DIR=/root/.cache/trtllm-wheels \
    TRTLLM_WHEEL_CACHE_MIRROR_DIR=/opt/trtllm_wheels \
    UV_PROJECT_ENVIRONMENT=/tmp/trtllm-build-venv \
    uv sync --verbose --link-mode symlink --locked --extra trtllm --no-install-project \
    2>&1 | tee "$TRTLLM_SYNC_LOG" \
    | awk '/\[TRTLLM_CCACHE\]|Ninja progress:/ { print; fflush() }'
TRTLLM_SYNC_STATUS=${PIPESTATUS[0]}
set -e
if [[ "${TRTLLM_SYNC_STATUS}" -ne 0 ]]; then
    echo "[ERROR] TRT-LLM uv sync failed with exit code ${TRTLLM_SYNC_STATUS}." >&2
    echo "[ERROR] Last 200 lines of captured uv output:" >&2
    tail -n 200 "$TRTLLM_SYNC_LOG" >&2
    rm -f "$TRTLLM_SYNC_LOG"
    exit "${TRTLLM_SYNC_STATUS}"
fi
rm -f "$TRTLLM_SYNC_LOG"

echo "TRT-LLM cache state after build:"
du -sh "${UV_CACHE_DIR}" /root/.cache/trtllm-wheels

# Worker-venv prefetch, phase 1 for the "trtllm"-stage actors:
# the dependency layer gave them a base-only warm; now that the tensorrt_llm wheel exists,
# top off the venv with the full extra set so that the added files hardlink in-layer.
# tensorrt_llm itself is new in this layer; trtllm-extra deps already present in the
# dependency layer's cache (e.g. tilelang) get copied up here, a small accepted cost.
# The dependency layer already wrote the actor list to /opt/actor_venvs.tsv, so this layer
# reuses it rather than re-deriving it -- one reader, one place it can go wrong.
while IFS=$'\t' read -r venv_name stage extras; do
    if [[ "$stage" != "trtllm" ]]; then
        continue
    fi
    venv_path="${NEMO_RL_VENV_DIR}/${venv_name}"
    uv venv --allow-existing "$venv_path"
    UV_PROJECT_ENVIRONMENT="$venv_path" UV_LINK_MODE=hardlink \
        TRTLLM_WHEEL_CACHE_DIR=/root/.cache/trtllm-wheels \
        TRTLLM_REQUIRE_CACHED_WHEEL=1 \
        uv sync --frozen $extras --no-install-project
done < /opt/actor_venvs.tsv

# Patch Mooncake libraries in the layer that creates the cache and venvs.
bash /usr/local/libexec/install_mooncake.sh "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}" "${UV_CACHE_DIR}"

# The main venv was never touched (the build ran in the throwaway venv), so
# the previous "restore the default environment" sync is no longer needed.
rm -rf /tmp/trtllm-build-venv

# The syncs above can repopulate the shared uv cache, so repeat the security
# cleanup performed in the preceding dependency layer.
find "${UV_CACHE_DIR}" -type d \
    \( -path "*ray/_private/runtime_env/agent/thirdparty_files/aiohttp*" \
       -o -path "*ray/_private/runtime_env/agent/thirdparty_files/yarl*" \) -exec rm -rf {} +

# Same for stale setuptools (see the comment in the preceding dependency layer).
bash /usr/local/libexec/prune_setuptools_cache.sh "${UV_CACHE_DIR}"

# Hand this layer's new cache and venv entries to the runtime UID. Entries from the
# dependency layer already belong to it, so only files created here change owner and none
# is copied up. Stays unconditional even when STRIP_UV_CACHE is set -- see the dependency
# layer's chown above for why.
find "${UV_CACHE_DIR}" "${NEMO_RL_VENV_DIR}" -xdev -uid 0 -exec chown -h "${RUNTIME_UID}:${RUNTIME_GID}" {} +
EOF

ENV PATH="/opt/nemo_rl_venv/bin:$PATH"

# Custom setup layer (override with: --build-context custom-setup=<dir> --build-arg CUSTOM_SETUP_FNAME=<script>)
# To skip: --build-arg CUSTOM_SETUP_FNAME=
ARG CUSTOM_SETUP_FNAME=install_apptainer.sh
RUN --mount=from=custom-setup,src=/,dst=/tmp/custom-setup --mount=type=secret,id=APPTAINER_GITHUB_TOKEN,env=GITHUB_TOKEN <<"EOF" bash -exu
if [[ -z "${CUSTOM_SETUP_FNAME}" ]]; then
    echo "CUSTOM_SETUP_FNAME is empty, skipping custom setup"
    exit 0
fi
cp /tmp/custom-setup/${CUSTOM_SETUP_FNAME} /opt/${CUSTOM_SETUP_FNAME}
bash -x /opt/${CUSTOM_SETUP_FNAME}
EOF

WORKDIR /opt/nemo-rl

FROM hermetic AS release

# Re-declare build args for this stage
ARG BASE_IMAGE
ARG UV_VERSION
ARG HYBRID_EP_MULTINODE
ARG BUILD_DYNAMO
ARG ETCD_VERSION=v3.5.21
ARG NATS_VERSION=v2.11.6
# Space-separated config paths whose NeMo Gym venvs are prefetched into the image
# (empty default = skip). Consumed by the gym prefetch RUN below.
ARG NEMO_GYM_PREFETCH_CONFIGS=
# Sandbox image for Gym's code_gen server, whose config rejects a null image. The prefetch
# dry run below starts it, so builds whose prefetch configs include code_gen must pass one.
ARG CODE_GEN_SANDBOX_IMAGE
ARG NEMO_RL_COMMIT
ARG NVIDIA_BUILD_ID
ARG NVIDIA_BUILD_REF
ARG RC_DATE=00.00
ARG TARGETARCH
ARG RUNTIME_UID
ARG RUNTIME_GID
ARG STRIP_UV_CACHE
ENV NEMO_RL_COMMIT=${NEMO_RL_COMMIT:-<unknown>}
ENV NVIDIA_BUILD_ID=${NVIDIA_BUILD_ID:-<unknown>}
ENV NVIDIA_BUILD_REF=${NVIDIA_BUILD_REF:-<unknown>}
LABEL com.nvidia.build.id="${NVIDIA_BUILD_ID}"
LABEL com.nvidia.build.ref="${NVIDIA_BUILD_REF}"

ENV NEMO_RL_DYNAMO_BIN_DIR=/opt/dynamo/bin

# AWS EFA OFI plugin discovery (p4d / p5 / p5en multi-node NCCL via SRD).
# The host's aws-efa-installer places libnccl-net-ofi.so under
# /opt/amazon/ofi-nccl/lib and libfabric under /opt/amazon/efa/lib. Without
# these on the linker search path, NCCL silently falls back to its socket
# transport. Register both via ld.so.conf.d (so `ldconfig` populates the cache
# once host paths are mounted at runtime) and LD_LIBRARY_PATH (so NCCL's
# dlopen resolves the plugin even before `ldconfig` is re-run).
RUN printf '%s\n' /opt/amazon/ofi-nccl/lib /opt/amazon/efa/lib \
        > /etc/ld.so.conf.d/aws-efa.conf
ENV LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:${LD_LIBRARY_PATH}"

# Copy in source from build context (defaults to cloned repo, can be overridden)
# Exclude pyproject.toml and uv.lock since those may be altered by build-custom-vllm.sh
COPY --from=nemo-rl --exclude=pyproject.toml --exclude=uv.lock . /opt/nemo-rl

# The control-plane binaries Dynamo serving starts. Default image builds skip them.
# Not a uv-writing RUN (install.sh only downloads etcd and nats-server), so it
# needs no uv cache mount.
RUN <<"EOF" bash -exu -o pipefail
if [[ "${BUILD_DYNAMO:-0}" != "1" ]]; then
    echo "BUILD_DYNAMO is not 1; skipping the Dynamo service binaries"
    exit 0
fi
bash docker/dynamo/install.sh
EOF
# Unshallow the repo to get the full history (in the case it was from the scratch layer).
# Potentially not necessary if the repo is passed in as a complete repository (w/ full git history),
# so do a quick check before trying to unshallow.
RUN git rev-parse --is-shallow-repository | grep -q true && git fetch --unshallow || true
# Packages to install over the locked ones in every worker venv
# that carries the vllm extra, e.g. to run the vLLM wheel on a torch built for a newer CUDA
# toolkit than the one uv.lock pins:
#   --build-arg VLLM_VENV_PACKAGE_OVERRIDES=torch==2.15.0+cu134,torchvision==0.29.2+cu134,torchaudio==2.11.1+cu134,triton==3.9.0,nvidia-cublas==13.7.0.27
# Comma-separated requirements, so the value survives build systems that pass it unquoted.
# VLLM_VENV_PACKAGE_OVERRIDES_INDEX is a comma-separated list of extra indexes. Nightly
# wheels work too: a requirement that names a pre-release (torch==2.16.0.dev20261116+cu135,
# vllm==0.34.0rc1.dev1193) lets uv pick one.
# uv.lock cannot express this per extra: the base project also requires torch, so a second
# torch index for the vllm extra conflicts with it in the same resolution fork. The venvs
# then no longer match uv.lock: anything that rebuilds them from the lock (a `uv sync`,
# `uv run --extra vllm`, NRL_FORCE_REBUILD_VENVS=true, or a different NEMO_RL_VENV_DIR)
# gets the locked packages back. Every venv with the vllm extra is changed, not only the
# vLLM engines (see nemo_rl/distributed/actor_environments.py).
# Override every torch companion package together: torchaudio refuses to import next to
# a torch built for a different CUDA version, and the workers import it through transformers.
ARG VLLM_VENV_PACKAGE_OVERRIDES=torch==2.15.0+cu134,torchvision==0.29.2+cu134,torchaudio==2.11.1+cu134,triton==3.9.0,nvidia-cublas==13.7.0.27
# The same for the worker venvs that carry the mcore extra (same index list): a Triton
# whose compiler knows sm_107, which the Triton 3.7.1 pinned by the locked torch does not,
# and the fla release whose kernels pass the autotune key validation of that Triton.
ARG MCORE_VENV_PACKAGE_OVERRIDES=triton==3.9.0,flash-linear-attention==0.6.0,fla-core==0.6.0
# The same for the worker venvs that carry the automodel extra, for the same reason.
ARG AUTOMODEL_VENV_PACKAGE_OVERRIDES=triton==3.9.0,flash-linear-attention==0.6.0,fla-core==0.6.0
ARG VLLM_VENV_PACKAGE_OVERRIDES_INDEX=https://download.pytorch.org/whl/cu134
RUN --mount=from=uv-cache-helper,src=/,dst=/tmp/uv-cache-helper \
    --mount=type=cache,id=uv-cache-${TARGETARCH}-${BASE_IMAGE}-${UV_VERSION}-${HYBRID_EP_MULTINODE},from=uv-cache-seed,source=.,target=/root/.uv-cache-store,sharing=locked <<"EOF" bash -exu
# Same materialize/sync-back/strip dance as the dependency-install and
# TRT-LLM RUNs -- this RUN's uv run/prefetch_venvs.py call below also needs
# the plain, same-filesystem UV_CACHE_DIR to hardlink installs from. Already
# exists from an earlier layer unless STRIP_UV_CACHE removed it there.
source /tmp/uv-cache-helper/uv_cache_mount.sh
uv_cache_restore
trap 'uv_cache_persist' EXIT

# Reuse the custom wheel the hermetic stage mirrored into /opt/trtllm_wheels
# (the runtime default of the TRT-LLM build backend). It lives in that layer,
# so it is present whether the TRT-LLM RUN executed on this builder or was
# restored from the layer cache; do not read it from the builder-local cache
# mount here. Normal uv artifacts stay in UV_CACHE_DIR.
export TRTLLM_WHEEL_CACHE_DIR=/opt/trtllm_wheels
export TRTLLM_REQUIRE_CACHED_WHEEL=1
# Worker-venv prefetch, phase 2: the nemo_rl project itself.
#
# The other half of the split described in the dependency stage. Every venv already holds
# its third-party packages, hardlinked in the layer that owns the uv cache. What was missing
# is nemo_rl, because the source did not exist back there. It does now (COPY above), so
# prefetch_venvs.py adds the editable install to each venv -- a .pth file, so this stays
# cheap -- and writes the python-<ClassName> wrapper scripts into /usr/local/bin.
#
# This is why the venvs cannot simply be built here in one pass: hardlinking against the
# dependency layer's cache from this layer would make overlayfs copy every wheel up.
# Build exactly the venvs phase 1 built, by name. Re-deriving the list here would
# mean filtering on the actor name again, which cannot tell that e.g.
# AsyncTrajectoryCollector needs the vLLM extra -- so under SKIP_VLLM_BUILD the two
# passes would disagree and this layer would build three venvs the dependency layer
# deliberately skipped. prefetch_venvs.py matches these positionally as substrings,
# and a full FQN matches only itself.
UV_LINK_MODE=hardlink uv run nemo_rl/utils/prefetch_venvs.py $(cut -f1 /opt/actor_venvs.tsv)
# override_venv_packages <extra> <comma-separated requirements> <extra modules to import>
# Installs the requirements over the locked packages in every worker venv with that extra.
override_venv_packages() {
    local extra="$1" requirements="$2" check_imports="$3"
    if [[ -z "${requirements}" ]]; then
        return 0
    fi
    # --no-config: pyproject.toml's override-dependencies would pin these back.
    # unsafe-best-match: the override index mirrors only some NVIDIA wheels, so each
    # package must be free to come from whichever index has the requested version.
    local overrides override_indexes index_url index_args=() overrides_file
    IFS=, read -ra overrides <<< "${requirements}"
    IFS=, read -ra override_indexes <<< "${VLLM_VENV_PACKAGE_OVERRIDES_INDEX}"
    for index_url in "${override_indexes[@]}"; do
        index_args+=(--index "${index_url}")
    done
    # Also pass the list as uv overrides: an overridden vllm wheel pins its own torch,
    # and the torch requested here must win over that pin.
    overrides_file="$(mktemp)"
    printf '%s\n' "${overrides[@]}" > "${overrides_file}"
    local venv_name stage extras venv_python venv_site venv_ptxas
    while IFS=$'\t' read -r venv_name stage extras; do
        if [[ " $extras " != *" ${extra} "* ]]; then
            continue
        fi
        # modelopt's NVFP4 kernels call a Triton API that Triton 3.9 removed.
        if [[ " $extras " == *" modelopt "* ]]; then
            echo "venv override [${extra}]: skipping ${venv_name} (modelopt extra)"
            continue
        fi
        venv_python="${NEMO_RL_VENV_DIR}/${venv_name}/bin/python"
        UV_LINK_MODE=hardlink uv pip install --no-config \
            --python "${venv_python}" \
            --default-index https://pypi.org/simple \
            "${index_args[@]}" \
            --index-strategy unsafe-best-match \
            --overrides "${overrides_file}" \
            "${overrides[@]}"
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
    done < /opt/actor_venvs.tsv
}
override_venv_packages vllm "${VLLM_VENV_PACKAGE_OVERRIDES:-}" ", vllm, transformers.audio_utils"
override_venv_packages mcore "${MCORE_VENV_PACKAGE_OVERRIDES:-}" ""
override_venv_packages automodel "${AUTOMODEL_VENV_PACKAGE_OVERRIDES:-}" ""
# The editable installs, wrapper metadata, and build-backend wheels added above are new in
# this layer; hand only those to the runtime UID so it can re-sync the venvs offline. Stays
# unconditional even when STRIP_UV_CACHE is set -- see the dependency layer's chown above
# for why.
find "${UV_CACHE_DIR}" "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}" -xdev -uid 0 \
    -exec chown -h "${RUNTIME_UID}:${RUNTIME_GID}" {} +
EOF

# Prefetch NeMo Gym internal venvs (gym servers like code_gen, math_with_judge, etc.)
# into the image. Gated on NEMO_GYM_PREFETCH_CONFIGS (no-op by default). Runs after the
# source COPY above so examples/nemo_gym/prefetch_venvs.py is present.
# UV_LINK_MODE=symlink below applies to this outer `uv run` only. The gym server venvs
# themselves are built in hardlink mode: examples/nemo_gym/prefetch_venvs.py pins
# UV_LINK_MODE=hardlink in the Gym actor's runtime_env, because Gym's setup scripts shell
# out to `uv pip install --no-cache`, which uv refuses to combine with symlink installs.
# Gym pins vllm==0.29.0; override it to vLLM's default prebuilt CUDA wheel so Gym's venvs share
# RL's torch/nvidia stack. UV_TORCH_BACKEND keeps torch on the same CUDA backend.
ARG NEMO_GYM_CUDA=cu130
ARG NEMO_GYM_VLLM_VERSION=0.29.0
RUN --mount=from=uv-cache-helper,src=/,dst=/tmp/uv-cache-helper \
    --mount=type=cache,id=uv-cache-${TARGETARCH}-${BASE_IMAGE}-${UV_VERSION}-${HYBRID_EP_MULTINODE},from=uv-cache-seed,source=.,target=/root/.uv-cache-store,sharing=locked <<"EOF" bash -exu
if [[ -n "${NEMO_GYM_PREFETCH_CONFIGS:-}" ]]; then
    # ether0 imports rdkit, whose bundled cairo links these libraries. The dry run below
    # starts ether0, and so does every job that runs it, but the base stage has no X11
    # libraries. swe_agents' `playwright install --with-deps` adds them only sometimes, and
    # never when no swe_agents config precedes ether0, so install them here. The install
    # stays inside this gate, so images built without prefetch configs don't get them.
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends libexpat1 libx11-6 libxext6 libxrender1
    apt-get clean
    rm -rf /var/lib/apt/lists/*
    # Same materialize/sync-back/strip dance as the other uv-writing RUNs.
    # The outer `uv run` here is symlink-mode (safe across the mount), but
    # prefetch_venvs.py's inner Gym venvs install with UV_LINK_MODE=hardlink,
    # which needs the plain same-filesystem UV_CACHE_DIR. Already exists from
    # an earlier layer unless STRIP_UV_CACHE removed it there.
    source /tmp/uv-cache-helper/uv_cache_mount.sh
    uv_cache_restore
    trap 'uv_cache_persist' EXIT
    case "${TARGETARCH:-amd64}" in arm64) WHEEL_ARCH=aarch64 ;; *) WHEEL_ARCH=x86_64 ;; esac
    GYM_VLLM_OVERRIDE=/opt/nemo-rl/.gym-vllm-override.txt
    printf 'vllm @ https://github.com/vllm-project/vllm/releases/download/v%s/vllm-%s-cp38-abi3-manylinux_2_28_%s.whl\n' \
        "${NEMO_GYM_VLLM_VERSION}" "${NEMO_GYM_VLLM_VERSION}" "${WHEEL_ARCH}" > "${GYM_VLLM_OVERRIDE}"
    UV_TORCH_BACKEND="${NEMO_GYM_CUDA}" \
    UV_OVERRIDE="${GYM_VLLM_OVERRIDE}" \
    UV_LINK_MODE=symlink uv run python examples/nemo_gym/prefetch_venvs.py $NEMO_GYM_PREFETCH_CONFIGS
    rm -f "${GYM_VLLM_OVERRIDE}"
fi
# Patch any Mooncake copies added by release-stage installs or Gym prefetch.
bash /usr/local/libexec/install_mooncake.sh "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}" "${UV_CACHE_DIR}"
# Release-stage editable installs and Gym prefetch can cache old build-only
# setuptools again. Prune after the final uv install, not just backend warmups.
bash /usr/local/libexec/prune_setuptools_cache.sh "${UV_CACHE_DIR}"
EOF
# ray's bundled Java worker jar ships an outdated httpcore5 with a known CVE
# (GHSA-hf6x-8p5f-cgmf). NeMo-RL never uses Ray's Java cross-language worker,
# and removing the jar doesn't affect ray.init(), remote tasks, actors, or
# ray.serve (verified in NVIDIA-NeMo/Gym#3779/#3826). Sweep every venv (base,
# per-backend worker venvs, gym-prefetched venvs) and the shared uv cache
# (UV_CACHE_DIR, under /opt) that it could have landed in; /root still holds the
# builder-local TRT-LLM caches.
RUN find /opt /root -name ray_dist.jar -delete
# Generate container fingerprint for frozen environment support
# Store outside /opt/nemo-rl to avoid being overwritten by user mounts
RUN python tools/generate_fingerprint.py > /opt/nemo_rl_container_fingerprint

# NOTICES.txt file points to where the OSS source code is archived
RUN echo "This distribution includes open source which is archived at the following URL: https://opensource.nvidia.com/oss/teams/nvidia/nemo-rl/${RC_DATE}:linux-${TARGETARCH}/index.html" > NOTICES.txt && \
    echo "For further inquiries or assistance, contact us at oss-requests@nvidia.com" >> NOTICES.txt

# Let an unprivileged runtime UID (for example 65532, the NeMo CI agent workloads) run this
# image, which stays root by default. Create its home and the writable runtime paths callers
# point caches and sources at, and hand it the prebuilt environment roots so it can create
# entries there. Only the directories change owner: a recursive chown would copy every
# hardlinked venv file into this layer. The uv cache and the venv contents already belong to
# it; the layers that created them set that.
RUN <<"EOF" bash -exu
getent group "${RUNTIME_GID}" >/dev/null || groupadd --gid "${RUNTIME_GID}" nemo-runtime
getent passwd "${RUNTIME_UID}" >/dev/null || useradd --no-log-init --uid "${RUNTIME_UID}" \
    --gid "${RUNTIME_GID}" --create-home --home-dir /home/nemo-runtime --shell /bin/bash nemo-runtime
install -d -o "${RUNTIME_UID}" -g "${RUNTIME_GID}" /home/nemo-runtime /nemo_run \
    "${NEMO_GYM_VENV_DIR}" /opt/nemo-rl-source /opt/nemo_rl_cache/uv /opt/nemo_rl_python
chown "${RUNTIME_UID}:${RUNTIME_GID}" /opt/nemo-rl "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}"
# Sweep up anything still root-owned in the cache and venvs (the arm64 build left
# nvidia/cusparselt root-owned). The runtime UID must be able to remove and replace files there
# when it re-syncs offline. Only root-owned entries are touched, so files that already belong to
# the runtime UID stay as they are and are not copied into this layer.
find "${UV_CACHE_DIR}" "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}" -xdev -uid 0 \
    -exec chown -h "${RUNTIME_UID}:${RUNTIME_GID}" {} +
# Local build contexts can come from a checkout with umask 0007. COPY preserves those
# root-owned modes; the runtime UID needs to read source files and traverse directories.
chmod -R a+rX /opt/nemo-rl
EOF
USER ${RUNTIME_UID}:${RUNTIME_GID}
RUN <<"EOF" bash -exu
uv --version
"${UV_PROJECT_ENVIRONMENT}/bin/python" --version
for dir in /home/nemo-runtime /nemo_run /opt/nemo-rl "${UV_PROJECT_ENVIRONMENT}" "${NEMO_RL_VENV_DIR}" \
        "${NEMO_GYM_VENV_DIR}" /opt/nemo-rl-source /opt/nemo_rl_cache/uv /opt/nemo_rl_python; do
    test -w "${dir}"
done
# The runtime UID owns the image's uv cache and the main venv's site-packages, and uv can open
# that cache and check the venv against the lock with no network: what an offline
# `uv run --extra <backend>` does before it installs the extra from the cache.
test "$(uv cache dir)" = "${UV_CACHE_DIR}"
test -O "${UV_CACHE_DIR}"
test -O "$("${UV_PROJECT_ENVIRONMENT}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
# STRIP_UV_CACHE builds intentionally ship an empty UV_CACHE_DIR (see the uv-writing
# RUNs above), so there is no offline extra-install capability left to verify here.
if [ -z "${STRIP_UV_CACHE:-}" ]; then
    UV_OFFLINE=1 uv sync --frozen --inexact --no-install-project --no-install-workspace
fi
EOF
USER root

# Export the builder-local uv cache as a separate scratch image, same pattern
# as the TRT-LLM ccache/wheel-cache below. CI builds this target immediately
# after the release target with the same Buildx builder, so it can read the
# cache mount without the uv/pip download cache ever entering the release image.
FROM base AS uv-cache-export
ARG BASE_IMAGE
ARG TARGETARCH
ARG UV_VERSION
ARG HYBRID_EP_MULTINODE
ARG UV_CACHE_EXPORT_NONCE
RUN --mount=type=bind,from=uv-cache-seed,source=.,target=/tmp/uv-cache-seed \
    --mount=type=cache,id=uv-cache-${TARGETARCH}-${BASE_IMAGE}-${UV_VERSION}-${HYBRID_EP_MULTINODE},from=uv-cache-seed,source=.,target=/root/.uv-cache-store,sharing=locked <<"EOF" bash -exu
echo "Exporting uv cache for build ${UV_CACHE_EXPORT_NONCE:-local}"
# The hermetic layer may have been reused from BuildKit without executing its
# RUN command, leaving this builder-local mount empty. Restore the seed only in
# that case; unconditionally merging it would resurrect wheels uv evicted.
if [[ -z "$(find /root/.uv-cache-store -mindepth 1 -print -quit)" ]]; then
    rsync -aH /tmp/uv-cache-seed/ /root/.uv-cache-store/
fi
mkdir -p /tmp/uv-cache-export
cp -a /root/.uv-cache-store/. /tmp/uv-cache-export/
# Keep only wheels built from source (e.g. DeepEP) in the next seed. Prebuilt
# wheels (torch, vLLM, ...) are downloaded again by the next build into
# UV_CACHE_DIR regardless, so versions the lock no longer uses don't pile up
# in the seed across every build that doesn't bump BASE_IMAGE, UV_VERSION, or
# HYBRID_EP_MULTINODE -- the only things that otherwise reset this cache.
UV_CACHE_DIR=/tmp/uv-cache-export uv cache prune --ci
echo "uv cache export payload:"
du -sh /tmp/uv-cache-export
EOF

FROM uv-cache-output-base AS uv-cache
COPY --link --from=uv-cache-export /tmp/uv-cache-export/ /
LABEL com.nvidia.nemo-rl.cache-layout="uv-v1"

# Export the builder-local ccache as a separate scratch image. CI builds this
# target immediately after the release target with the same Buildx builder, so
# it can read the cache mount without adding ccache data to the release image.
FROM base AS trtllm-ccache-export
ARG BASE_IMAGE
ARG CCACHE_EXPORT_NONCE
ARG CCACHE_EXPORT_MODE=full
ARG TARGETARCH
RUN --mount=type=bind,from=trtllm-ccache-seed,source=.,target=/tmp/trtllm-ccache-seed \
    --mount=type=cache,id=trtllm-ccache-${TARGETARCH}-${BASE_IMAGE},target=/root/.cache/ccache,sharing=locked <<"EOF" bash -exu
# Make this export run once per CI build instead of reusing an older layer.
echo "Exporting TRT-LLM ccache for build ${CCACHE_EXPORT_NONCE:-local} (${CCACHE_EXPORT_MODE})"
# The hermetic layer may have been reused from BuildKit without executing its
# RUN command, leaving this builder-local mount empty. Restore the seed only in
# that case; unconditionally merging it would resurrect entries ccache evicted.
if [[ -z "$(find /root/.cache/ccache -mindepth 1 -print -quit)" ]]; then
    rsync -a /tmp/trtllm-ccache-seed/ /root/.cache/ccache/
fi
echo "TRT-LLM ccache state before export:"
ccache --show-stats
mkdir -p /tmp/trtllm-ccache-export
case "${CCACHE_EXPORT_MODE}" in
    incremental)
        # The output image inherits the seed layers, so copy only files whose
        # content or metadata differs from the seed into the new top layer.
        rsync -aH --checksum \
            --compare-dest=/tmp/trtllm-ccache-seed/ \
            /root/.cache/ccache/ /tmp/trtllm-ccache-export/
        ;;
    full)
        cp -a /root/.cache/ccache/. /tmp/trtllm-ccache-export/
        ;;
    *)
        echo "Unsupported CCACHE_EXPORT_MODE: ${CCACHE_EXPORT_MODE}" >&2
        exit 1
        ;;
esac
echo "TRT-LLM ccache export payload:"
du -sh /tmp/trtllm-ccache-export
CCACHE_HAS_DELTA=true
if [[ "${CCACHE_EXPORT_MODE}" == "incremental" ]] && \
    [[ -z "$(find /tmp/trtllm-ccache-export -mindepth 1 ! -type d -print -quit)" ]]; then
    CCACHE_HAS_DELTA=false
fi
echo "TRT-LLM ccache export has delta: ${CCACHE_HAS_DELTA}"
printf '%s\n' "${CCACHE_HAS_DELTA}" > /tmp/trtllm-ccache-export-has-delta
EOF

FROM trtllm-ccache-output-base AS trtllm-ccache
COPY --link --from=trtllm-ccache-export /tmp/trtllm-ccache-export/ /
LABEL com.nvidia.nemo-rl.cache-layout="incremental-v1"

# Export only the custom TRT-LLM wheels. Normal downloads stay in the shared uv
# cache, while this small cache mount survives changes to the late TRT layer.
FROM base AS trtllm-wheel-cache-export
ARG BASE_IMAGE
ARG TARGETARCH
ARG WHEEL_CACHE_EXPORT_MODE=full
ARG WHEEL_CACHE_EXPORT_NONCE
RUN --mount=type=bind,from=trtllm-wheel-cache-seed,source=.,target=/tmp/trtllm-wheel-cache-seed \
    --mount=type=cache,id=trtllm-wheel-cache-${TARGETARCH}-${BASE_IMAGE},from=trtllm-wheel-cache-seed,source=.,target=/root/.cache/trtllm-wheels,sharing=locked <<"EOF" bash -exu
echo "Exporting TRT-LLM wheel cache for build ${WHEEL_CACHE_EXPORT_NONCE:-local} (${WHEEL_CACHE_EXPORT_MODE})"
# If the hermetic TRT-LLM RUN was a BuildKit cache hit, this builder-local mount is empty;
# restore the seed before exporting it.
if [[ -z "$(find /root/.cache/trtllm-wheels -mindepth 1 -print -quit)" ]]; then
    rsync -a /tmp/trtllm-wheel-cache-seed/ /root/.cache/trtllm-wheels/
fi
mkdir -p /tmp/trtllm-wheel-cache-export
case "${WHEEL_CACHE_EXPORT_MODE}" in
    incremental)
        rsync -aH --checksum \
            --compare-dest=/tmp/trtllm-wheel-cache-seed/ \
            /root/.cache/trtllm-wheels/ /tmp/trtllm-wheel-cache-export/
        ;;
    full)
        cp -a /root/.cache/trtllm-wheels/. /tmp/trtllm-wheel-cache-export/
        ;;
    *)
        echo "Unsupported WHEEL_CACHE_EXPORT_MODE: ${WHEEL_CACHE_EXPORT_MODE}" >&2
        exit 1
        ;;
esac
echo "TRT-LLM wheel cache export payload:"
du -sh /tmp/trtllm-wheel-cache-export
WHEEL_CACHE_HAS_DELTA=true
if [[ "${WHEEL_CACHE_EXPORT_MODE}" == "incremental" ]] && \
    [[ -z "$(find /tmp/trtllm-wheel-cache-export -mindepth 1 ! -type d -print -quit)" ]]; then
    WHEEL_CACHE_HAS_DELTA=false
fi
echo "TRT-LLM wheel cache export has delta: ${WHEEL_CACHE_HAS_DELTA}"
printf '%s\n' "${WHEEL_CACHE_HAS_DELTA}" > /tmp/trtllm-wheel-cache-export-has-delta
EOF

FROM trtllm-wheel-cache-output-base AS trtllm-wheel-cache
COPY --link --from=trtllm-wheel-cache-export /tmp/trtllm-wheel-cache-export/ /
LABEL com.nvidia.nemo-rl.cache-layout="incremental-v1"

# Export only the delta decisions so CI can avoid pushing no-op incremental
# cache layers. This target stays small even when the cache seeds are large.
FROM scratch AS trtllm-cache-export-status
COPY --from=trtllm-ccache-export /tmp/trtllm-ccache-export-has-delta /ccache-has-delta
COPY --from=trtllm-wheel-cache-export /tmp/trtllm-wheel-cache-export-has-delta /wheel-has-delta
