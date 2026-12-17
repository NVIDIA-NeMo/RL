# Workspaces

First-party packages built from this repo that also install on their own, outside NeMo RL. Their tests live in the normal `tests/` tree.

Research projects are uv workspace members, but they live in `research/`.

| Package | What it is |
|---|---|
| [`vllm_plugins/`](vllm_plugins/) | NeMo RL's vLLM plugin: every change NeMo RL makes to vLLM, as a vLLM plugin that loads in every vLLM process. One package per vLLM minor version; NeMo RL installs the one for its pinned vLLM through a `[tool.uv.sources]` path in the root `pyproject.toml`. Installs into a stock vLLM image too. See [vLLM Patches and Plugins](../fern/versions/nightly/pages/vllm-patches-and-plugins.md). |
