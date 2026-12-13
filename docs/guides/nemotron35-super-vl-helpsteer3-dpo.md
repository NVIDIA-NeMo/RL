# Nemotron 3.5 Super VL LoRA DPO on HelpSteer3 Code

This text-only recipe trains `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` on the Code domain of [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3), configuration `preference`.
It uses native DPO with the AutoModel backend, a frozen starting reference, and rank-16 / alpha-32 LoRA adapters.

## Validation status and hardware

The historical recipe completed one epoch on **8 H100 80GB GPUs** with expert parallelism 8, tensor parallelism 1, and context parallelism 1.
That run used NeMo RL `d782199b778cf48f55a41e5a3e680a85aadbcf18` and AutoModel `9d875a6d3fafe1d101e2d22c39a80d06b3c2ba5d`.
This recipe ports that setup to the current `policy.automodel_cfg` schema and native DPO entry points.
**A GPU training and checkpoint-restoration rerun of this port is pending.**

The historical run sampled a peak of 79.64 GiB per GPU and about 799 GiB host RAM across the node; these observations are not minimum requirements.
The configured sequence cap is 8,192, but the longest historical padded sequence was 6,528 tokens.
Run the longest-pair smoke on the target hardware before committing to a full epoch.

## Prepare the environment

Follow [the installation guide](../about/installation.md) and [cluster instructions](../cluster.md), using this checkout and its pinned AutoModel dependency on the driver and workers.
Cache the BF16 model, tokenizer, and HelpSteer3 dataset before requesting GPUs.
Keep Hugging Face cache locations consistent across workers, record the resolved model/dataset revisions for reproduction, and avoid logging raw dataset rows to external services.

The recipe disables the model's MTP training head and uses the text tokenizer path.
The positive LoRA scope covers language-model Mamba projections, attention projections, and MoE latent/shared projections; it excludes routed experts, routers, vision/projector, and the language-model head.
With the Transformer Engine optimizer's FP32 master weights, the base and adapters use BF16 storage; optimizer updates retain FP32 masters.
The initialization fix matches adapter storage to the selected base load dtype and leaves FP32-loaded models with FP32 adapters.

## Audit complete split coverage on CPU

From the repository root:

```bash
CONFIG=examples/configs/recipes/llm/dpo-nemotron3.5-super-vl-120BA12B-1n8g-automodel-ep8-lora-helpsteer3.yaml
uv run examples/supervl35_dpo/run.py --config "$CONFIG" --audit-only
```

The example filters raw `domain == "code"` rows before using the native HelpSteer3 formatter.
Negative preferences choose response 1, positive preferences choose response 2, and ties retain the native behavior of using response 1 on both sides.
The recorded splits contain **8,419 training pairs** (114 ties) and **438 validation pairs** (six ties).
Ties contribute no preference gradient; the preference magnitude does not weight the loss.

The audit checks every real pair's loss mask and token lengths, rejecting any pair that preprocessing would mask for exceeding the sequence cap.
At eight pairs per step, five zero-loss synthetic rows fill the final batch, giving 8,424 slots and **1,053 updates per epoch**.
Synthetic rows are deep copies so collation cannot change real data.
Validation retains all 438 rows, including the partial final batch.
The command prints `DATA_COVERAGE` with counts and lengths before initializing Ray or requesting training GPUs.

## Smoke and train

On a dedicated allocation of eight GPUs:

```bash
uv run examples/supervl35_dpo/run.py --config "$CONFIG" --smoke
```

The smoke uses the longest 16 processed pairs, ordered by the longer chosen/rejected sequence, for two optimizer updates.
It disables validation and checkpoint saving; it tests model setup and forward/backward execution, not checkpoint restoration.
Masking a real pair fails the audit instead of silently omitting it.

For the complete epoch, use a fresh checkpoint directory:

```bash
uv run examples/supervl35_dpo/run.py --config "$CONFIG" \
  checkpointing.checkpoint_dir=results/helpsteer3-code-lora-dpo \
  logger.log_dir=logs/helpsteer3-code-lora-dpo \
  logger.wandb_enabled=true \
  logger.wandb.project=helpsteer3-code-dpo \
  logger.wandb.name=nemotron35-super-vl-lora
```

The helper uses the standard config loader and CLI overrides, then native `dpo.setup` and `dpo_train`.
It removes inherited AdamW-only `foreach` and `fused` defaults when selecting the recipe's Transformer Engine FusedAdam; explicit CLI overrides are applied afterward.
Use this helper rather than `examples/run_dpo.py` for the complete-split recipe: it adds the zero-loss final-batch rows before the native drop-last training loader.
The full run checks that the configured step budget can cover all requested epochs and that validation covers the complete split.

The objective is pure DPO: beta (`dpo.reference_policy_kl_penalty`) **0.05**, SFT weight **0**, and summed response-token log probabilities.
Learning rate is **5e-6** with the inherited warmup schedule.
Checkpoint/validation cadence is 250 steps, with validation at start and end and optimizer checkpointing enabled.
Use a unique output directory per run; see [the DPO guide](dpo.md) for validation metric names used by checkpoint selection.

## Checkpoints and quality evaluation

Inspect the native `step_N/policy/weights` checkpoint directory and its adapter configuration/tensors before running downstream generation.
Use the saved configuration and matching base model to restore the adapter; verify the expected target modules, rank/alpha, and saved tensor values on every training/serving rank.
A completed smoke alone does not establish checkpoint-restoration correctness.
The historical restore audit compared all 464 saved adapter tensors bitwise on every worker before a forward-only diagnostic.

For quality claims, generate from the base and restored adapter using identical tasks, prompts, decoding settings and token budgets, then run the same executable tests.
Report preference diagnostics separately from generated-code correctness.

## Historical results and limitations

| Measurement | Historical result |
| --- | --- |
| Complete training | 8,419 pairs, 1,053 updates |
| Official Code validation | 438 pairs; loss **0.5024**, strict reference-relative preference accuracy **77.40%** |
| Posthoc context-disjoint validation subset | 159 pairs; loss **0.5199**, accuracy **78.62%** |
| HumanEval+ expanded tests | Base **152/164**, final LoRA **150/164** |

Of the 438 official validation rows, 263 repeat exact training comparisons and 279 share training contexts.
The context-disjoint subset was selected after training from monitored validation and is not an independent test set.
At initialization the policy equals the reference: preference loss is `log(2)` and strict reference-relative accuracy is zero because every margin ties.
These observations do not mean that base-model coding accuracy is zero.
The HumanEval+ comparison did **not** demonstrate improved generated-code correctness.
These numbers describe the historical checkout, not a GPU validation of the current port.

Related contribution discussion: [proposal #5666](https://github.com/NVIDIA-NeMo/RL/issues/5666).
