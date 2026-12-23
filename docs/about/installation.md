# Installation and Prerequisites

## Docker Quickstart

The fastest way to get started is with the pre-built NGC container, which includes all system dependencies (CUDA, cuDNN, vLLM, SGLang) pre-installed and removes the need for manual system-level setup.

```sh
# Pull the latest stable release
docker pull nvcr.io/nvidia/nemo-rl:latest

# Clone the repo (needed to mount your source into the container)
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
cd nemo-rl

# Set HuggingFace variables in your shell before running (recommended):
# export HF_TOKEN=hf_...                        # required for gated models (e.g. Llama)
# export HF_HOME=~/.cache/huggingface           # model and tokenizer cache
# export HF_DATASETS_CACHE=~/.cache/huggingface/datasets  # dataset cache

# Launch the container
docker run --rm -it \
  -u root \
  --runtime=nvidia \
  --gpus all \
  --shm-size=64g \
  --ulimit memlock=-1 \
  -v $PWD:/opt/nemo-rl \
  -v ${HF_HOME:-$HOME/.cache/huggingface}:/hf_home \
  -v ${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}:/hf_datasets_cache \
  -e HF_HOME=/hf_home \
  -e HF_DATASETS_CACHE=/hf_datasets_cache \
  -e HF_TOKEN \
  -e WANDB_API_KEY \
  -w /opt/nemo-rl \
  nvcr.io/nvidia/nemo-rl:latest \
  bash
```

Once inside the container, run any training command directly:

```sh
uv run python examples/run_grpo.py
```

For instructions on building your own image (e.g. from a custom branch), see the [Docker documentation](../docker.md).

## Clone the Repository

Clone **NeMo RL** with submodules:

```sh
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
cd nemo-rl

# If you have already cloned without the recursive option, you can initialize the submodules recursively
git submodule update --init --recursive

# Different branches of the repo can have different pinned versions of these third-party submodules. Ensure
# submodules are automatically updated after switching branches or pulling updates by configuring git with:
# git config submodule.recurse true

# **NOTE**: this setting will not download **new** or remove **old** submodules with the branch's changes.
# You will have to run the full `git submodule update --init --recursive` command in these situations.
```

## Install System Dependencies

### cuDNN (For Megatron Backend)

If you are using the Megatron backend on bare metal (outside of a container), you may need to install the cuDNN headers. Here is how you check and install them:

```sh
# Check if you have libcudnn installed
dpkg -l | grep cudnn.*cuda

# Find the version you need here: https://developer.nvidia.com/cudnn-downloads?target_os=Linux&target_arch=x86_64&Distribution=Ubuntu&target_version=24.04&target_type=deb_network
# As an example, these are the "Linux Ubuntu 24.04 x86_64" instructions
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cudnn  # Will install cuDNN meta packages that point to the latest versions
# sudo apt install cudnn9-cuda-13  # Will install cuDNN version 9.x.x compiled for cuda 13.x (CUDA 13 — current primary)
# sudo apt install cudnn9-cuda-13-2  # Will install cuDNN version 9.x.x compiled for cuda 13.2 specifically
```

### cmake and ninja-build (For SGLang / vLLM Builds)

Building SGLang (and some vLLM components) from source requires `cmake` and `ninja-build`. These are pre-installed in the NeMo RL container, but must be installed manually on bare metal:

```sh
sudo apt-get update
sudo apt-get install -y cmake ninja-build
```

> [!NOTE]
> The NeMo RL container installs cmake 3.31.1 directly from the [Kitware GitHub releases](https://github.com/Kitware/CMake/releases) to ensure a recent version. If your system's `apt` cmake is too old (check with `cmake --version`), you can install the same version manually:
>
> ```sh
> CMAKE_VERSION=3.31.1
> ARCH=$(uname -m)
> CMAKE_INSTALLER="cmake-${CMAKE_VERSION}-linux-${ARCH}"
> curl -fsSL -o "${CMAKE_INSTALLER}.tar.gz" \
>     "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/${CMAKE_INSTALLER}.tar.gz"
> tar -xzf "${CMAKE_INSTALLER}.tar.gz"
> sudo cp -r "${CMAKE_INSTALLER}/bin/"* /usr/local/bin/
> sudo cp -r "${CMAKE_INSTALLER}/share/"* /usr/local/share/
> rm -rf "${CMAKE_INSTALLER}" "${CMAKE_INSTALLER}.tar.gz"
> ```

### libibverbs (For vLLM Dependencies)

If you encounter problems when installing vllm's dependency `deepspeed` on bare-metal (outside of a container), you may need to install `libibverbs-dev`:

```sh
sudo apt-get update
sudo apt-get install libibverbs-dev
```

## Install UV Package Manager

For faster setup and environment isolation, we use [uv](https://docs.astral.sh/uv/).

Follow [these instructions](https://docs.astral.sh/uv/getting-started/installation/) to install uv.

NeMo RL requires one exact uv version, set by `required-version` in `pyproject.toml`. With any other version, uv stops and names the one it needs.

Quick install of that version:
```sh
curl -LsSf https://astral.sh/uv/0.13.6/install.sh | sh
```

If you installed uv with pip instead, use `pip install uv==0.13.6`.

## Create Virtual Environment

Initialize the NeMo RL project virtual environment:

```sh
uv venv
```

> [!NOTE]
> Please do not use `-p/--python` and instead allow `uv venv` to read it from `.python-version`.
> This ensures that the version of python used is always what we prescribe.

## Configure cuDNN for Transformer Engine (Bare Metal Only)

> [!IMPORTANT]
> **Skip this section if you are using the NeMo RL container** — these environment variables are already set in the Dockerfile.
>
> When running on bare metal (outside a container), your system may have a different cuDNN version than the pip-installed `nvidia-cudnn-cu13` package. Transformer Engine (TE) prioritizes system libraries by default, which can cause version mismatch crashes or force fallback to slower attention backends (UnfusedDotProductAttention instead of FusedAttention).
>
> Set these environment variables before running any commands:
>
> ```sh
> # Point TE at the pip-installed cuDNN (adjust path if UV_PROJECT_ENVIRONMENT is set)
> export CUDNN_HOME=.venv/lib/python3.13/site-packages/nvidia/cudnn
> export LD_LIBRARY_PATH=".venv/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
>
> # Verify TE picks up the correct cuDNN version (TE is in the mcore extra).
> # The version should match the nvidia-cudnn-cu13 pin in pyproject.toml.
> uv run --extra mcore python -c "import transformer_engine.pytorch as te; print(te.get_cudnn_version())"
> ```

## Using UV to Run Commands

Use `uv run` to launch all commands. It handles pip installing implicitly and ensures your environment is up to date with our lock file.

```sh
# Example: Run GRPO with Automodel backend
uv run python examples/run_grpo.py

# Example: Run GRPO with Megatron backend
uv run python examples/run_grpo.py --config examples/configs/grpo_math_1B_megatron.yaml
```

> [!NOTE]
> - It is not recommended to activate the `venv`, and you should use `uv run <command>` instead to execute scripts within the managed environment.
>   This ensures consistent environment usage across different shells and sessions.
> - Ensure your system has the appropriate CUDA drivers installed, and that your PyTorch version is compatible with both your CUDA setup and hardware.
> - If you update your environment in `pyproject.toml`, it is necessary to force a rebuild of the virtual environments by setting `NRL_FORCE_REBUILD_VENVS=true` next time you launch a run.
> - **Reminder**: Don't forget to set your `HF_HOME`, `WANDB_API_KEY`, and `HF_DATASETS_CACHE` (if needed). You'll need to do a `hf auth login` as well for Llama models.

