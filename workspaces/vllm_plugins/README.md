# NeMo RL's vLLM plugins

One package per vLLM minor version. Each is complete on its own: it has its own distribution name (`nemo-rl-vllm-plugin-<minor>`), the same import package (`nemo_rl_vllm_plugin`) and the same vLLM entry point (`nemo_rl`), and it supports only its own vLLM minor version. Install exactly one.

| Folder | vLLM | Used by NeMo RL |
|---|---|---|
| [`vllm_0_33`](vllm_0_33/) | 0.33 | yes: the root `pyproject.toml` depends on it |

NeMo RL depends on the package for its pinned vLLM through a `[tool.uv.sources]` path, not as a workspace member, so only that one is in `uv.lock`. The others stay in the tree for people who run NeMo RL with another vLLM.

How to add a package for a new vLLM, and how each change is written and tested: [vLLM Patches and Plugins](../../docs/vllm-patches-and-plugins.md).

To install one into a stock vLLM image:

```sh
pip install --no-deps workspaces/vllm_plugins/vllm_0_33
```

`--no-deps` keeps pip away from the image's vLLM and torch.
