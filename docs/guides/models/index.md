# Model Guides

Model-family guidance for post-training with NeMo RL. Each family hub links to version-specific pages covering recipe selection, recommended generation settings, and known issues. Recipe YAML files under `examples/configs/recipes/` remain the source of truth; these pages explain *when and why* to choose a recipe.

For the full list of supported models, see [Model Support](../../about/model-support.md).

## Families

- **[DeepSeek](deepseek/index.md)** — DeepSeek V4 Flash GRPO with AutoModel training and block-FP8 vLLM generation.
- **[Ergo](ergo/index.md)** — Amazon Ergo GRPO with AutoModel training on GB200: SGLang BF16 synchronous reference results, and the status of vLLM BF16 asynchronous generation.
- **[GLM](glm/index.md)** — GLM-5.1 and GLM-5.2 GRPO recipes on the Megatron backend, colocated and non-colocated with vLLM.
- **[Gemma](gemma/index.md)** — Gemma 4 text-only DAPO and VLM GRPO recipes on AutoModel, including Context Parallel layouts for the text-only variants.
- **[Inkling](inkling/index.md)** — Inkling 2 Small GRPO with AutoModel training on GB200, comparing SGLang BF16 synchronous and vLLM MXFP8 asynchronous generation, and Inkling 2 Mini (looped) GRPO with SGLang BF16 on 2 GB200 nodes.
- **[MiniMax](minimax/index.md)** — MiniMax-M3 GRPO with AutoModel training and BF16 vLLM generation, including validated scope and known limitations.
- **[Nemotron](nemotron/index.md)** — post-training recipes for Nemotron 3 Nano, Nano Omni, Super, Ultra, and Nemotron 3.5 Lightning, spanning the Megatron and AutoModel backends.
- **[Qwen](qwen/index.md)** — Qwen3.5 and Qwen3.8 LLM and VLM recipes (dense and MoE), with backend availability documented per version and thinking-mode generation-length guidance.

Other model-specific guides currently live directly under [Guides](../../index.md) and are migrated into this hub as their guidance grows.

```{toctree}
:hidden:

deepseek/index.md
ergo/index.md
glm/index.md
gemma/index.md
inkling/index.md
minimax/index.md
nemotron/index.md
qwen/index.md
```
