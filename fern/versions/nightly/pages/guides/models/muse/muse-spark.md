---
title: "Muse Spark"
---
The [Muse Spark GRPO recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-muse-spark-816b-44n8g-automodel-ep32pp9-single-controller-full-batch.yaml) trains the language model of [Muse Spark Open 816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) on DAPO-Math-17K. It freezes the vision and audio towers and uses vLLM for text-only rollouts.

## Run the recipe

Start a 44-node Ray cluster with eight H100 80 GB GPUs per node using the [cluster guide](/environment-start/cluster), and ensure every node can access the checkpoint. Run the recipe from the repository root on the head node.

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-muse-spark-816b-44n8g-automodel-ep32pp9-single-controller-full-batch.yaml
```

Append `policy.model_name=/path/to/checkpoint` to use a local checkpoint. The recipe runs up to 100 steps with checkpointing disabled. Append `grpo.max_num_steps=3` for a short smoke test.

## Training and generation

SingleController coordinates two separate GPU groups.

| Workload | Nodes | GPUs | Parallelism |
| --- | ---: | ---: | --- |
| AutoModel training | 36 | 288 | PP9, EP32, DP32 |
| vLLM generation | 8 | 64 | TP8, PP8, EP8 |

Each step uses 32 prompts with 16 completions per prompt, for a global batch of 512 sequences. Each sequence allows up to 1,024 prompt tokens and 2,048 generated tokens. SingleController waits for the full batch before training and syncs the updated policy weights to vLLM before the next rollout.

AutoModel uses BF16 weights, FP32 Adam moments, and activation checkpointing. Each data-parallel rank processes 16 single-sequence microbatches.
