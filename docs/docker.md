# Build Docker Images

This guide explains how to build the NeMo RL Docker image.

The **release** image is our recommended option as it provides the most complete environment. It includes the base image with pre-fetched NeMo RL python packages in the `uv` cache, plus the nemo-rl source code and pre-fetched virtual environments for isolated workers. This is the ideal choice for production deployments.

## Building the Release Image

```sh
# Self-contained build (default: builds from main):
docker buildx build -f docker/Dockerfile \
    --tag <registry>/nemo-rl:latest \
    --push .

# Self-contained build (specific git ref):
docker buildx build -f docker/Dockerfile \
    --build-arg NRL_GIT_REF=r0.8.0 \
    --tag <registry>/nemo-rl:r0.8.0 \
    --push .

# Self-contained build (remote NeMo RL source; no need for a local clone of NeMo RL):
docker buildx build -f docker/Dockerfile \
    --build-arg NRL_GIT_REF=r0.8.0 \
    --tag <registry>/nemo-rl:r0.8.0 \
    --push https://github.com/NVIDIA-NeMo/RL.git

# Local NeMo RL source override:
docker buildx build --build-context nemo-rl=. -f docker/Dockerfile \
    --tag <registry>/nemo-rl:latest \
    --push .
```

> [!NOTE]
> The `--tag <registry>/nemo-rl:latest --push` flags are not necessary if you just want to build locally.

## Worker Virtual Environments in the Image

Each Ray actor runs in a virtual environment under `/opt/ray_venvs` (`NEMO_RL_VENV_DIR`). Actors that need the same set of extras share one environment, so the image builds one per distinct set of extras instead of one per actor:

```text
/opt/ray_venvs/extras-mcore-nemo_gym/                               # the shared environment
/opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker -> extras-mcore-nemo_gym
```

The path named after the actor still works, so nothing changes at run time. Setting `NRL_FORCE_REBUILD_VENVS=true` replaces an actor's link with its own environment and leaves the shared one untouched.

To list which actors share an environment in your source tree, run:

```sh
python nemo_rl/distributed/actor_environments.py all
```

Each output line is one environment: its name, the build stage, the `uv sync` flags, and the actors that use it.

## uv Cache Pruning

The release image ships `uv`'s download cache (`/opt/nemo_rl_cache/uv`) so an unprivileged runtime user can later run `uv run --extra <backend>` fully offline. Each build starts that cache from a BuildKit cache mount (seeded from the `uv-cache` registry image), and `uv` only ever adds to it: it never removes a version a prior `uv.lock` pinned and the current one doesn't. The seed export's `uv cache prune --ci` drops prebuilt wheels but keeps every version ever built from source, and a long-lived builder's cache mount keeps everything.

Right after that cache is restored, before any `uv sync`, `docker/prune_uv_cache.py` removes exactly those superseded entries: index wheels and source builds whose `(package, version)` the current `uv.lock` no longer pins, and git builds/checkouts for commits it no longer pins, across every extra (installed in this build or not). Running first means it only judges restored content, so the build-isolation dependencies the syncs resolve outside `uv.lock` (setuptools, a build-time torch, ...) are kept. It runs in the same layer the syncs fill, because deleting files in a later layer only hides them and the image still ships them, and the result is synced back into the cache mount. It never removes a wheel the offline-install promise depends on, since that promise is itself "every wheel `uv.lock` could need." This runs automatically on every build; there is no flag to disable it.

## Building Only Some Backends

Each backend is a uv extra (`vllm`, `sglang`, `mcore`, `automodel`, `modelopt`, `nemo_gym`, `trtllm`). By default the image builds all of them. To build only the ones you use, list them in `NRL_EXTRAS`:

```sh
docker buildx build -f docker/Dockerfile \
    --build-arg NRL_EXTRAS="mcore vllm nemo_gym" \
    --tag <registry>/nemo-rl:latest \
    .
```

| Build argument | Default | Effect |
|---|---|---|
| `NRL_EXTRAS` | all extras | Only these extras are installed, and only the worker virtual environments that need no other extra are prefetched. An unknown name fails the build. |
| `NRL_GROUPS` | all dependency groups | Dependency groups to install in the main virtual environment, for example `build`. `uv run` always installs the default groups (`dev`, `build`), so this can only leave out the others (`docs`, `test`). |

The Rust toolchain is only installed when `sglang` is built.

> [!NOTE]
> A backend left out of the build is fetched and built on first use, which can add a long setup time to that run.

`NRL_EXTRAS` replaces the `SKIP_VLLM_BUILD`, `SKIP_SGLANG_BUILD` and `SKIP_TRTLLM_BUILD` arguments, and passing one of them now fails the build. To leave a backend out, list the others. For example, `SKIP_SGLANG_BUILD=1` with `SKIP_TRTLLM_BUILD=1` becomes:

```sh
--build-arg NRL_EXTRAS="vllm mcore automodel modelopt nemo_gym"
```

## Compiling for Fewer GPU Types

Several dependencies compile CUDA code once per GPU architecture, and that is most of a cold build. By default most of them compile for Hopper (`9.0`), GB200 (`10.0`) and GB300 (`10.3`); flash-attn compiles for four types (`80;90;100;120`). To compile for one GPU type only, narrow the lists. This builds for GB300 only:

```sh
docker buildx build -f docker/Dockerfile \
    --build-arg TORCH_CUDA_ARCH_LIST=10.3 \
    --build-arg NVTE_CUDA_ARCHS=100 \
    --build-arg FLASH_ATTN_CUDA_ARCHS=100 \
    --build-arg FLASH_MLA_DISABLE_SM90=1 \
    --tag <registry>/nemo-rl:latest \
    .
```

flash-attn has no separate GB300 target, so it stays at `100`. Transformer Engine's `100` already includes its GB300 (`103a`) kernels.

| Build argument | Default | Read by |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `9.0 10.0 10.3` | PyTorch C++/CUDA extension builds such as DeepEP. Also kept in the image: the Megatron backend refuses to start without it, and Megatron-Core compiles a small extension at run time. |
| `NVTE_CUDA_ARCHS` | `90;100` | Transformer Engine. |
| `FLASH_ATTN_CUDA_ARCHS` | flash-attn's own default | flash-attn. |
| `FLASH_MLA_DISABLE_SM90` | unset | FlashMLA. Set to `1` to skip its Hopper kernels. |
| `NVCC_THREADS` | each package's own default (flash-attn `4`, FlashMLA `32`, fast-hadamard-transform `4`) | flash-attn, FlashMLA and fast-hadamard-transform (threads per `nvcc` call). |

Not narrowed by these settings: causal-conv1d, mamba-ssm and fast-hadamard-transform compile a fixed list of GPU types; FlashMLA always compiles its Blackwell kernels; TensorRT-LLM uses its own list (`90-real;100-real`), which is not a build argument.

Each combination of the first four settings gets its own uv cache, so a wheel compiled for one list is never reused for another. `NVCC_THREADS` does not change the wheel and is not part of that cache key.

## Stripping the uv Cache

By default, the release image keeps `uv`'s download cache (`/opt/nemo_rl_cache/uv`) on disk. This lets the image's unprivileged runtime user re-run `uv run --extra <backend>` fully offline, since every wheel it could need is already cached in the image. The tradeoff is a larger image.

For size-sensitive builds that don't need that offline capability, drop the cache from the final image with `STRIP_UV_CACHE`:

```sh
docker buildx build -f docker/Dockerfile \
    --build-arg STRIP_UV_CACHE=1 \
    --tag <registry>/nemo-rl:latest \
    .
```

> [!NOTE]
> On a long-lived local builder, BuildKit's cache mount (keyed by base image, uv version, the HybridEP setting, and the GPU-type build args) persists across builds regardless of `STRIP_UV_CACHE` -- it just controls whether a copy also ships in the image layers. To reset that mount, run `docker buildx prune --filter type=exec.cachemount`.

## Root-Only Image

The image runs as root by default, but it is also prepared for an unprivileged user (`RUNTIME_UID`/`RUNTIME_GID`, default `65532`): that user is created, and the uv cache and the virtual environments are handed to it. If the image will only ever run as root, skip that work with `ROOT_ONLY`:

```sh
docker buildx build -f docker/Dockerfile \
    --build-arg ROOT_ONLY=1 \
    --tag <registry>/nemo-rl:latest \
    .
```

Any non-empty value turns it on, including `0` and `false`.

| Image | Runs as | What works |
|---|---|---|
| Default | root or UID `65532` | Everything. UID `65532` owns the uv cache and the virtual environments. |
| `ROOT_ONLY=1` | root | Everything. |
| `ROOT_ONLY=1` | any other UID | It can read and run what is installed. It cannot write the uv cache, the virtual environments or `/opt/nemo-rl`, and it has no home directory, so there is no offline `uv run --extra` and no re-sync. |

## NeMo Gym Source From Another Directory

NeMo Gym is installed from `3rdparty/Gym-workspace/Gym` inside the NeMo RL source. To build with a Gym tree that lives somewhere else, pass it as the `nemo-gym` build context. It is copied to the same path in the image, so `pyproject.toml` and `uv.lock` do not change, as long as that Gym has the same dependencies as the pinned one:

```sh
docker buildx build -f docker/Dockerfile \
    --build-context nemo-gym=<path-to-gym> \
    --tag <registry>/nemo-rl:latest \
    .
```

If its dependencies differ, put that Gym at `3rdparty/Gym-workspace/Gym` in a NeMo RL checkout, relock NeMo RL there, and pass that checkout with `--build-context nemo-rl=<path-to-nemo-rl>`. It already holds the Gym, so `nemo-gym` is then optional. Otherwise the build fails late, at `uv lock --check`.

The image records which Gym it holds in `/opt/nemo_rl_gym_source`: `pinned` when it matches the Gym in the NeMo RL source, or `external (differs from the pinned Gym)` with the number of differing files.

## Prebuilding NeMo Gym Environments

NeMo Gym servers (for example `code_gen` or `math_with_judge`) each run in their own virtual environment. By default the image has none of them, and they are built when a job first starts each server. To build them into the image instead, list one or more NeMo Gym configs in `NEMO_GYM_PREFETCH_CONFIGS`. The environments go in `/opt/gym_venvs` (`NEMO_GYM_VENV_DIR`):

```sh
docker buildx build -f docker/Dockerfile \
    --build-arg NEMO_GYM_PREFETCH_CONFIGS="examples/nemo_gym/prefetch_ultra_all_envs.yaml" \
    --tag <registry>/nemo-rl:latest \
    .
```

- It needs the `nemo_gym` extra. If `NRL_EXTRAS` leaves it out, the build fails.
- Each config must be under `examples/` (or inside the NeMo Gym tree). This step runs before the rest of the NeMo RL source is copied in, so a config anywhere else is not found.
- `nemo_gym_env.yaml` is not read here, for the same reason.
- This step is slow, but a change only to the rest of `nemo_rl/`, `tools/`, `tests/` or `docs/` does not re-run it. A change under `examples/`, to the dependencies (`pyproject.toml`, `uv.lock`, `3rdparty/`, which includes NeMo Gym) or to the build arguments does.

## Example: a Smaller Image for One Setup

The build arguments above can be combined. This builds only the Megatron, vLLM and NeMo Gym backends, for GB300 only, to run as root, with a Gym tree from another directory:

```sh
docker buildx build -f docker/Dockerfile \
    --build-arg NRL_EXTRAS="mcore vllm nemo_gym" \
    --build-arg TORCH_CUDA_ARCH_LIST=10.3 \
    --build-arg NVTE_CUDA_ARCHS=100 \
    --build-arg FLASH_ATTN_CUDA_ARCHS=100 \
    --build-arg FLASH_MLA_DISABLE_SM90=1 \
    --build-arg ROOT_ONLY=1 \
    --build-arg STRIP_UV_CACHE=1 \
    --build-context nemo-gym=<path-to-gym> \
    --tag <registry>/nemo-rl:latest \
    .
```

| Setting | Section |
|---|---|
| `NRL_EXTRAS`, `NRL_GROUPS` | [Building Only Some Backends](#building-only-some-backends) |
| `TORCH_CUDA_ARCH_LIST`, `NVTE_CUDA_ARCHS`, `FLASH_ATTN_CUDA_ARCHS`, `FLASH_MLA_DISABLE_SM90`, `NVCC_THREADS` | [Compiling for Fewer GPU Types](#compiling-for-fewer-gpu-types) |
| `ROOT_ONLY` | [Root-Only Image](#root-only-image) |
| `STRIP_UV_CACHE` | [Stripping the uv Cache](#stripping-the-uv-cache) |
| `nemo-gym` build context | [NeMo Gym Source From Another Directory](#nemo-gym-source-from-another-directory) |
| `NEMO_GYM_PREFETCH_CONFIGS` | [Prebuilding NeMo Gym Environments](#prebuilding-nemo-gym-environments) |

## Custom Setup Commands

By default, the Docker image installs [apptainer](https://apptainer.org/) (with a `singularity` symlink) via a pluggable `custom-setup` build stage. The default script is `docker/install_apptainer.sh`. You can override or skip this step at build time.

### Override with a custom script

Create a directory containing your setup script(s), then pass it as a build context along with the script filename:

```sh
# my-setup-dir/my_script.sh
#!/bin/bash
set -euo pipefail
apt-get update && apt-get install -y my-custom-package
apt-get clean && rm -rf /var/lib/apt/lists/*
```

```sh
docker buildx build \
  --build-context custom-setup=my-setup-dir/ \
  --build-arg CUSTOM_SETUP_FNAME=my_script.sh \
  -f docker/Dockerfile --tag <registry>/nemo-rl:latest .
```

### Skip custom setup entirely

To build without any custom setup commands, set `CUSTOM_SETUP_FNAME` to empty:

```sh
docker buildx build --build-arg CUSTOM_SETUP_FNAME= -f docker/Dockerfile --tag <registry>/nemo-rl:latest .
```
