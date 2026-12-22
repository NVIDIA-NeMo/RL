# Workspaces

First-party packages built from this repo that also install on their own, outside NeMo RL. Each one is a uv workspace member (`[tool.uv.workspace]` in the root `pyproject.toml`), so NeMo RL depends on it through the shared `uv.lock`, and its tests live in the normal `tests/` tree.

Research projects are workspace members too, but they live in `research/`.

| Package | What it is |
|---|---|
| [`nemo_rl_vllm_plugin`](nemo_rl_vllm_plugin/) | Every change NeMo RL makes to vLLM, as a vLLM plugin that loads in every vLLM process. Installs into a stock vLLM image too. See [vLLM Patches and Plugins](../fern/versions/nightly/pages/vllm-patches-and-plugins.md). |
