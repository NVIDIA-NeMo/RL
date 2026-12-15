---
title: "Muse Glimmer"
---
The [Muse Glimmer 30B 4k GRPO recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-muse-glimmer-30b-4n8g-automodel-single-controller-4k.yaml) post-trains the language model on DAPO-Math-17K. It starts from the released [Muse-Glimmer-30B checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-30B) and uses the SingleController to coordinate AutoModel training and vLLM generation.

## Run the recipe

Start a Ray cluster on four nodes with eight H100 80 GB GPUs per node using the [cluster guide](/environment-start/cluster). Run the following command on the head node from the repository root:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-muse-glimmer-30b-4n8g-automodel-single-controller-4k.yaml
```

Two nodes train the policy with BF16 and FSDP2, with activation checkpointing and a microbatch size of one. The other two nodes generate rollouts with four vLLM replicas, each using tensor parallel size four. The AutoModel and vLLM versions are pinned by the repository. To use a local copy of the checkpoint, pass `policy.model_name=/path/to/checkpoint`; the tokenizer inherits that path.

## Training settings

- **Sequence length.** Training uses prompts shorter than 2,048 tokens after chat formatting and generates up to 2,048 tokens within the 4,096-token context. Generation stops on either the end-of-turn token (200008) or the end-of-text token (200001).
- **Text-only training.** The vision tower is frozen, and vLLM uses `language_model_only: true` for the math rollouts.
- **GRPO update.** Each optimizer step uses 32 prompts with 16 completions each. The loss uses sequence-mean normalization. A k3 KL loss with coefficient `0.01` anchors the policy to the initial checkpoint and requires reference-policy log probabilities.
- **Validation.** The recipe evaluates AIME-2024 every five optimizer steps and at the end of training. Each evaluation uses up to 960 prompts with one completion per prompt and logs `validation/accuracy`.

## Reference results

The figure compares the legacy GRPO run (blue) and SingleController run (orange) at the same 4k context length. The horizontal axis counts optimizer updates across job restarts. The training panels show raw measurements and a trailing ten-step mean.

![Six panels comparing 4k GRPO validation accuracy, training reward, generation KL error, reference KL penalty, generated tokens per sample and truncation rate.](../../../assets/muse-glimmer/muse_glimmer_4k_grpo_curve.png)

SingleController completed 276 training steps. At step 275, AIME-2024 accuracy was 38.96% for SingleController and 41.25% for legacy GRPO.

