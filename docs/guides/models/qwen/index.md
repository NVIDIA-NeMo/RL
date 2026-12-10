# Qwen

This is the landing page for Qwen model guidance in NeMo RL. It links to version-specific subpages and points to the recipes and known issues for each supported variant.

For the full list of supported Qwen models, see [Model Support](../../../about/model-support.md).

## Version Guides

- **[Qwen3.8](qwen3-8.md)** — initial dense `Qwen3.8-27B` text-only GRPO support on the Megatron backend, with a low-cost functional nightly recipe.
- **[Qwen4-35B-A3B](qwen4-35b-a3b.md)** — Functionally Ready (early access) text-only GRPO on the AutoModel backend with vLLM generation, validated for 100 steps on 4 x 4 GB200. This guide covers the open-PR dependencies, example recipes, reference results, and known issues.
- **[Qwen3.5](qwen3-5.md)** — LLM and VLM recipes for `Qwen3.5-9B-Base`, `Qwen3.5-35B-A3B-Base`, and `Qwen3.5-397B-A17B` on the Megatron and AutoModel backends. This guide covers backend and parallelism support, example recipes, and the `flash-linear-attention` performance notes.

Subpages for other Qwen versions are added as distinct, recipe-backed guidance accumulates. Until then, the GRPO, evaluation, and recipe YAML files remain the source of truth for those models.

> [!NOTE]
> Qwen3 and Qwen3.5 thinking models need a large generation budget. See [Qwen3.5 → Example Recipes](qwen3-5.md#example-recipes) for the `max_new_tokens` guidance.

```{toctree}
:hidden:

qwen3-5.md
qwen3-8.md
qwen4-35b-a3b.md
```
