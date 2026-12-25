---
title: "Exporting Checkpoints to Hugging Face Format"
---
NeMo RL provides two checkpoint formats for Hugging Face models: Torch distributed and Hugging Face format. Torch distributed is used by default for efficiency, and Hugging Face format is provided for compatibility with Hugging Face's `AutoModel.from_pretrained` API. Note that Hugging Face format checkpoints save only the model weights, ignoring the optimizer states. It is recommended to use Torch distributed format to save intermediate checkpoints and to save a Hugging Face checkpoint only at the end of training. 

## Automodel consolidated checkpoints

Automodel-backed policies accept three canonical values for `policy.automodel_cfg.checkpoint.save_consolidated`: quoted `"false"`, `"final"`, and `"every"`.
`"final"` exports Hugging Face weights only after a completed training run; timeout checkpoints remain resumable distributed checkpoints and are not treated as final saves.

> [!IMPORTANT]
> NeMo RL no longer accepts YAML booleans for `save_consolidated`. Migrate `checkpointing.save_consolidated: false` to `policy.automodel_cfg.checkpoint.save_consolidated: "false"`, and migrate `checkpointing.save_consolidated: true` to `policy.automodel_cfg.checkpoint.save_consolidated: "every"`.
> PPO value models use the corresponding `value.automodel_cfg.checkpoint` fields.

## Converting Torch Distributed Checkpoints to Hugging Face Format

A checkpoint converter is provided to convert a Torch distributed checkpoint to Hugging Face format after training:

```sh
uv run examples/converters/convert_dcp_to_hf.py --config=<YAML CONFIG USED DURING TRAINING> <ANY CONFIG OVERRIDES USED DURING TRAINING> --dcp-ckpt-path=<PATH TO DIST CHECKPOINT TO CONVERT> --hf-ckpt-path=<WHERE TO SAVE HF CHECKPOINT>
```

Usually Hugging Face checkpoints keep the weights and tokenizer together (which we also recommend for provenance). You can copy it afterwards. Here's an end-to-end example:

```sh
# Change to your appropriate checkpoint directory
CKPT_DIR=results/sft/step_10

uv run examples/converters/convert_dcp_to_hf.py --config=$CKPT_DIR/config.yaml --dcp-ckpt-path=$CKPT_DIR/policy/weights --hf-ckpt-path=${CKPT_DIR}-hf
rsync -ahP $CKPT_DIR/policy/tokenizer ${CKPT_DIR}-hf/
```

## Converting Automodel Draft Checkpoints to Hugging Face Format

With draft co-training on the Automodel backend (`policy.draft.enabled: true`), each checkpoint saves the drafter as a Torch distributed checkpoint in `policy/draft`, beside `policy/weights`. To serve the trained drafter from a file, for example as a frozen drafter in vLLM's `speculative_config.model`, convert it with:

```sh
CKPT_DIR=results/grpo/step_10

uv run --extra automodel examples/converters/convert_draft_dcp_to_hf.py --dcp-ckpt-path=$CKPT_DIR/policy/weights --hf-ckpt-path=${CKPT_DIR}-draft-hf
```

The output holds `model.safetensors` and the `config.json` of the draft checkpoint the run started from (`policy.draft.model_name`, recorded with the draft checkpoint; pass `--draft-model-name` if it has moved). The converter refuses a drafter whose tensor names or shapes differ from that checkpoint's, casts each tensor to that checkpoint's dtype, and reads the written file back before the output directory appears.

A co-trained drafter also carries its own `embed_tokens.weight` and `lm_head.weight`, which the converter keeps by default. Pass `--omit-embed-and-head` to leave them out: vLLM then serves the drafter with the target model's embedding and head, and the checkpoint carries no target-owned keys, the convention of the Megatron DFlash export. With `train_embed_and_head: true` (the default) the drafter trained its own copies, and leaving them out serves it with the target's instead. A drafter with a reduced vocabulary (a `d2t` map, as in EAGLE-3) always keeps its own, and the converter refuses the option for it.

## Converting Megatron Checkpoints to Hugging Face Format

For models that were originally trained using the Megatron-LM backend, a separate converter is available to convert Megatron checkpoints to Hugging Face format. This script requires Megatron-Core, so make sure to launch the conversion with the `mcore` extra. 

Use `--hf-model-name` argument to override the model name mentioned in `config.yaml`. This is useful for models like GPT-OSS whose base checkpoint precision(mxfp4) is different from supported export precision(bfloat16) in Megatron-Bridge, [Ref](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/examples/models/gpt_oss).

For example,
```sh
CKPT_DIR=results/sft/step_10

uv run --extra mcore examples/converters/convert_megatron_to_hf.py \
  --config=$CKPT_DIR/config.yaml \
  --hf-model-name <repo>/model_name \
  --megatron-ckpt-path=$CKPT_DIR/policy/weights/iter_0000000/ \
  --hf-ckpt-path=<path_to_save_hf_ckpt>
```

## Converting Megatron LoRA Adapter Checkpoints to Hugging Face Format

When training with [LoRA (Low-Rank Adaptation)](/guides/lora) on the Megatron backend, the resulting checkpoint contains only the adapter weights alongside the base model configuration. The `convert_lora_to_hf.py` script supports two export modes:

- **Merged**: fold the LoRA adapter into the base model and export a single standalone HuggingFace checkpoint.
- **Adapter-only**: export only the LoRA adapter weights in [HuggingFace PEFT](https://huggingface.co/docs/peft/en/index) format, keeping the base model separate.

This script requires Megatron-Core, so make sure to launch with the `mcore` extra.

<span id="option-a-merged-checkpoint"></span>

### Option A — Merged checkpoint

Loads the base model, applies the LoRA adapter weights on top, and saves the merged result in HuggingFace format. The output can be used directly with `AutoModelForCausalLM.from_pretrained` or served with vLLM using the [evaluation workflow](/about/evaluation).

**Example:**

```sh
uv run --extra mcore python examples/converters/convert_lora_to_hf.py \
    --base-ckpt <path_to_base_megatron_checkpoint>/iter_0000000 \
    --adapter-ckpt <path_to_lora_adapter_checkpoint>/iter_0000000 \
    --hf-model-name <huggingface_model_name> \
    --hf-ckpt-path <output_path_for_merged_hf_model>
```

<span id="option-b-adapter-only-peft-format"></span>

### Option B — Adapter-only (PEFT format)

Exports only the LoRA adapter weights in HuggingFace PEFT format without merging into the base model. This is useful when you want to serve the base model and adapter separately (e.g. with vLLM's LoRA support).

Although the output is adapter-only, the converter still needs `--base-ckpt` to reconstruct the Megatron model, apply the LoRA modules, and load the adapter weights before exporting them to PEFT format.

**Example:**

```sh
uv run --extra mcore python examples/converters/convert_lora_to_hf.py \
    --base-ckpt <path_to_base_megatron_checkpoint>/iter_0000000 \
    --adapter-only \
    --adapter-ckpt <path_to_lora_adapter_checkpoint>/iter_0000000 \
    --hf-model-name <huggingface_model_name> \
    --hf-ckpt-path <output_path_for_hf_adapter>
```

### Arguments

| Argument | Description |
|---|---|
| `--base-ckpt` | Path to the base model's Megatron checkpoint directory (the `iter_XXXXXXX` folder). Required for both merged and adapter-only export. |
| `--adapter-ckpt` | Path to the LoRA adapter's Megatron checkpoint directory (must contain a `run_config.yaml` with a `peft` section). |
| `--hf-model-name` | HuggingFace model identifier used to resolve the model architecture and tokenizer (e.g. `Qwen/Qwen2.5-7B`). |
| `--hf-ckpt-path` | Output directory for the exported HuggingFace checkpoint or adapter. Must not already exist. |
| `--adapter-only` | Export only the LoRA adapter in HuggingFace PEFT format without merging into the base model. |

<span id="object-storage-checkpoints-msc-s3"></span>

## Object-storage checkpoints (MSC / S3)

`checkpointing.checkpoint_dir` (and `policy.pretrained_checkpoint.path`) may be an `msc://<profile>/<prefix>` URL instead of a filesystem path. Checkpoints are then written to and resumed from object storage through [Multi-Storage Client](https://github.com/NVIDIA/multi-storage-client) (MSC), for example S3. Ordinary paths are unaffected.

```yaml
checkpointing:
  checkpoint_dir: msc://my-s3/runs/grpo-llama-1b   # profile `my-s3` is defined in MSC_CONFIG
  save_data_plane: false                           # required for msc:// (no data-plane snapshots yet)
```

- **Profile:** point `MSC_CONFIG` at an MSC JSON/YAML config on every Ray process, e.g. `{"profiles": {"my-s3": {"storage_provider": {"type": "s3", "options": {"base_path": "<bucket>/<prefix>", "region_name": "us-east-2"}}}}}`. Credentials come from the usual AWS environment/role chain; keep them out of the config file.
- **Publish marker:** a step is written directly under `step_N/` and only becomes visible to resume and retention after an `_SUCCESS` object is written once every shard (including async writes) has finished. An unfinished step is never resumed.
- **No overwrite:** saving into an existing `step_N` raises `FileExistsError`; use a fresh `checkpoint_dir` prefix for a new run.
- **Resuming:** use the same `max_num_steps` (or compatible LR-scheduler settings) as the run that wrote the checkpoint; Megatron validates the scheduler state on load.
- **Support:** Megatron policy backend; dataloader state for all algorithms (`save_dataloader_state`); async GRPO, including its replay buffer and rollout state (`replay_buffer.pt`, `rollouts.pt`), as long as `save_data_plane=false`; SingleController (async) with one dataloader, `checkpointing.metric_name=null` and `save_data_plane=false`. SingleController cannot snapshot its data plane to `msc://`, so a resume restores weights and the dataloader cursor and regenerates the buffered rollouts (a warning says so at setup). Checkpointed SingleController runs with multiple dataloaders require a POSIX checkpoint directory and replay snapshots; see the [SingleController GRPO requirements](../guides/grpo#singlecontroller-grpo).
- **Trust:** resume deserializes `torch` pickles (`train_dataloader*.pt`) from the bucket; only point `msc://` at storage you control.

## Checkpoint publish hooks

`checkpointing.publish_hooks` lists dotted paths of functions to call once a checkpoint is published, for example to notify an external system that a new step can be evaluated or converted.

```yaml
checkpointing:
  publish_hooks:
    - my_package.notify.checkpoint_ready
```

```python
from nemo_rl.utils.checkpoint import PublishedCheckpoint


def checkpoint_ready(checkpoint: PublishedCheckpoint) -> None:
    ...
```

`PublishedCheckpoint` has `step`, `path` and `is_periodic`; new fields may be added, so hooks keep working as it grows.

- **When:** after `step_N` is published (renamed locally, or `_SUCCESS` written on `msc://`), never for a failed write or publication. `path` is the published directory and may be an `msc://` URI.
  - `is_periodic` says whether the step is a multiple of `save_period`. Fault-tolerance (`ft_save_period`), time-limit, early-stop and last-step saves are periodic only when their step is a multiple of `save_period`, so a hook that skips non-periodic saves can miss the final model.
  - Retention keeps periodic saves (limited by `keep_top_k` when that is set). It keeps a non-periodic save only while it is the latest checkpoint or among the latest `ft_keep_latest_k`. When neither `keep_top_k` nor `ft_keep_latest_k` is set, retention deletes nothing.
- **Where:** in config order, on the thread that publishes the checkpoint. Every built-in training loop publishes on the background finalization thread (inside the controller actor under SingleController and SFT v2), which the next save and training exit wait for. Keep hooks bounded (use timeouts) so they cannot stall training.
- **Failures:** an exception is reported as a warning and the checkpoint stays published. Calls are not retried or replayed, and retention (`keep_top_k`, `ft_keep_latest_k`) may later delete a step a hook was told about.
