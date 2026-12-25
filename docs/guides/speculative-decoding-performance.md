# Compare rollouts with DFlash and DSpark

These experimental recipes let vLLM propose several tokens per decoding step
with a fixed public drafter. The policy verifies the proposals. Only the policy
trains and receives weight updates. For joint training, see
[Automodel speculative decoding](automodel-speculative-decoding.md).

## Choose a recipe

Each recipe pins the drafter to the linked Hugging Face revision. The token
count is the maximum number of proposals per step. It can differ from the
checkpoint's block size when a position is reserved for the anchor token.

| Target | Recipe | Tokens | Drafter revision |
| --- | --- | ---: | --- |
| Nemotron 3 Super | [DFlash](../../examples/configs/recipes/llm/performance/grpo-nemotron3-super-120BA12B-32n4g-dflash.yaml) | 7 | [RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-speculator.dflash](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-speculator.dflash/tree/a8e83b58947ff6570b4e589cbfd6c07ea9231b95) |
| Nemotron 3 Ultra | [DFlash](../../examples/configs/recipes/llm/performance/grpo-nemotron3-ultra-550BA55B-64n4g-async-1off-dflash.yaml) | 7 | [RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-speculator.dflash](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-speculator.dflash/tree/e431e6cb3ccbac6a0b1e3fa7d34557b6153ac4ec) |
| Nemotron 3.5 Super VL | [DSpark](../../examples/configs/recipes/llm/performance/dapo-nemotron3.5-super-vl-120BA12B-16n4g-automodel-dspark.yaml) | 8 | [RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark/tree/93eee2b4085162e6d69a9da504f409ae462e5b17) |
| Llama 3.1 8B Instruct | [DFlash](../../examples/configs/recipes/llm/performance/grpo-llama3.1-8b-instruct-2n4g-dflash.yaml) | 9 | [z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat/tree/d3af30def9601abdd10810aba220d692f0e803f0) |
| Llama 3.1 8B Instruct | [DSpark](../../examples/configs/recipes/llm/performance/grpo-llama3.1-8b-instruct-2n4g-dspark.yaml) | 7 | [weifanjiang/llama3.1-8b-it.speculators.dspark](https://huggingface.co/weifanjiang/llama3.1-8b-it.speculators.dspark/tree/110d99b89501e3007a893da937d9560e087243c0) |
| Qwen3 30B A3B | [DFlash](../../examples/configs/recipes/llm/performance/grpo-qwen3-30ba3b-4n4g-dflash.yaml) | 7 | [RedHatAI/Qwen3-30B-A3B-speculator.dflash](https://huggingface.co/RedHatAI/Qwen3-30B-A3B-speculator.dflash/tree/ceed60f57a25e4116b9e33b2883b98749eb3a564) |
| Qwen3 30B A3B | [DSpark](../../examples/configs/recipes/llm/performance/grpo-qwen3-30ba3b-4n4g-dspark.yaml) | 8 | [CMBTech/CMB-Qwen3-30B-A3B-DSpark-preview](https://huggingface.co/CMBTech/CMB-Qwen3-30B-A3B-DSpark-preview/tree/8886bbc2c880ada0ea6d21d8c3f45fdb3dab8c0f) |
| Qwen3 32B | [DFlash](../../examples/configs/recipes/llm/performance/grpo-qwen3-32b-4n4g-dflash.yaml) | 15 | [AICP-Labs/qwen3-32b-dflash-en-zh](https://huggingface.co/AICP-Labs/qwen3-32b-dflash-en-zh/tree/68ccc7fd27b104271321b179a2959c759dce5eef) |

Make the target and drafter checkpoints available to all generation workers.
Llama 3.1 requires access to the Meta target. The Nemotron 3.5 recipe runs the
Super **VL** checkpoint on the text-only DAPO task with MTP disabled.

The Nemotron 3 Super and Ultra drafter cards name FP8 verifiers. These recipes
use the BF16 targets for training and rollout. Check model loading, acceptance,
and reward on your hardware before drawing performance conclusions. The
[Ultra baseline](../../examples/configs/recipes/llm/performance/grpo-nemotron3-ultra-550BA55B-64n4g-async-1off.yaml)
adapts the Super async math workload to 32 four-GPU training nodes and 32
four-GPU generation nodes. The topology and speedups have not been benchmarked.

## Run a comparison

Use the YAML named in each recipe's `defaults` as the baseline. On a matching
allocation, run the baseline and then the speculative configuration. For
example, Llama 3.1 uses two nodes with four GPUs each.

```bash
recipes=examples/configs/recipes/llm/performance
uv run examples/run_grpo.py --config "$recipes/grpo-llama3.1-8b-instruct-2n4g.yaml"
uv run examples/run_grpo.py --config "$recipes/grpo-llama3.1-8b-instruct-2n4g-dflash.yaml"
```

Keep the target checkpoint, prompts, sampling settings, batch size, and GPU
allocation fixed. For Nemotron 3 Super, also set
`policy.generation.vllm_cfg.discard_weights_on_sleep=false` on the baseline.
The policy refit cannot restore a discarded fixed drafter.

Exclude startup and warmup from both runs. Compare generated tokens per second
and end-to-end step time alongside response length and reward. Track acceptance
over training as the policy moves away from the drafter's original verifier.
