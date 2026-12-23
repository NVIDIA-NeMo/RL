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

**Checkpointing is disabled by default.** To save training checkpoints, append `checkpointing.save.enabled=true checkpointing.checkpoint_dir=/shared/path/to/results`. The directory must be accessible at the same path on all nodes.

## Key Recipe Settings

| Setting | Value |
| --- | --- |
| Training dataset | DAPO-Math-17K |
| Global batch | 32 prompts × 16 completions = 512 sequences |
| Context length | Fewer than 1,024 prompt tokens after chat formatting and up to 2,048 generated tokens within a 3,072-token context window |
| Pipeline microbatches | 16 microbatches of one sequence per data-parallel rank (DP32) |
| Optimizer | FusedAdam with FP32 moments and `1e-6` peak learning rate |
| Memory management | Activation checkpointing and optimizer offload during log-probability computation |

## Known Limitations

- **Long-run convergence.** We limited testing to short runs because of the high cost of idle training GPUs. Long-run convergence remains unverified.
- **Rollout performance.** The recipe has not been tuned for throughput. Generating rollouts takes most of each step, and SingleController waits for the full batch before starting the policy update.
- **Earlier experiments.** See the [reference training curves](https://github.com/NVIDIA-NeMo/RL/blob/8265987e69fc7ccf62e200eafb02a6310e38b379/docs/guides/models/muse/muse-spark.md#reference-training-curves) for 30 steps of GRPO with colocated training on H100 and asynchronous training on GB200. Both runs used different configurations from this SingleController recipe.
