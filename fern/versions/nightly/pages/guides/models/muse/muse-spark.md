---
title: "Muse Spark"
---
This guide covers text-only GRPO for [Muse Spark Open 816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) with the [SingleController](/guides/single-controller) full-batch runtime.

## Support Status

| Model | Runtime | Training backend | Generation backend |
| --- | --- | --- | --- |
| `meta-models/Muse-Spark-Open-816B-A42B` | SingleController (full-batch) | AutoModel (BF16, PP9 + EP32) | vLLM (BF16, TP8 + PP8 + EP8) |

## What's Supported

- **Model scope.** GRPO updates all language model parameters while the vision and audio towers remain frozen and vLLM runs in language-only mode.
- **Runtime.** SingleController collects all 512 sequences before each optimizer update, then sends the updated weights to vLLM before the next rollout.
- **Deployment.** The non-colocated recipe uses 44 nodes with 8 H100 80 GB GPUs each. AutoModel runs on 36 nodes (288 GPUs), and a single vLLM engine spans the remaining 8 nodes (64 GPUs).

## Reference Recipe and Launch

Launch the [Muse Spark 816B GRPO recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-muse-spark-816b-44n8g-automodel-ep32pp9-single-controller-full-batch.yaml) on a [44-node Ray cluster](/environment-start/cluster) with the checkpoint accessible to all nodes. Run the command below from the repository root on the head node.

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-muse-spark-816b-44n8g-automodel-ep32pp9-single-controller-full-batch.yaml
```

To use a local checkpoint, append `policy.model_name=/path/to/checkpoint`.

## Key Recipe Settings

| Setting | Value |
| --- | --- |
| Training dataset | DAPO-Math-17K |
| Global batch | 32 prompts × 16 completions = 512 sequences |
| Context length | Up to 1,024 prompt tokens and 2,048 generated tokens (3,072 total) |
| Pipeline microbatches | 16 microbatches of one sequence per data-parallel rank (DP32) |
| Optimizer | FusedAdam with FP32 moments and `1e-6` peak learning rate |
| Memory management | Activation checkpointing and optimizer offload during log-probability computation |

## Known Limitations

- **Long-run convergence.** In this 44-node setup, the GPUs on the 36 training nodes sit idle for most of each step while the 8 vLLM nodes generate rollouts. The cost of keeping those GPUs idle has limited testing to short runs, so long-run convergence remains unverified. The three-step [smoke test](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/test_suites/llm/grpo-muse-spark-816b-44n8g-automodel-ep32pp9-single-controller-full-batch.sh) runs on demand.
- **Checkpointing.** Checkpoint saving is disabled by default. Enable it before launching if you need to resume an interrupted run.
