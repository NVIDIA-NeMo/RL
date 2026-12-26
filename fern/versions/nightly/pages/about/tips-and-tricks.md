---
title: "Tips and Tricks"
---
## Missing Submodules Error

If you forget to initialize the NeMo and Megatron submodules when cloning the NeMo-RL repository, you may run into an error like this:

```sh
ModuleNotFoundError: No module named 'megatron'
```

If you see this error, there is likely an issue with your virtual environments. To fix this, first initialize the submodules:

```sh
git submodule update --init --recursive
```

and then force a rebuild of the virtual environments by setting `NRL_FORCE_REBUILD_VENVS=true` next time you launch a run:

```sh
NRL_FORCE_REBUILD_VENVS=true uv run examples/run_grpo.py ...
```

## Memory Fragmentation

Large amounts of memory fragmentation might occur when running models without support for FlashAttention2. If OOM occurs after a few iterations of training, it may help to tweak the allocator settings to reduce memory fragmentation. To do so, specify [`max_split_size_mb`](https://docs.pytorch.org/docs/2.12/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf) at **either** one of the following places:

1. Launch training with:

```sh
# This will globally apply to all Ray actors
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 uv run python examples/run_dpo.py ...
```

2. Make the change more permanently by adding this flag in the training configuration:

```yaml
policy:
  # ...
  automodel_cfg:
    env_vars:
      PYTORCH_CUDA_ALLOC_CONF: "max_split_size_mb:64"
```

## Training Memory for Long Outputs (Automodel)

With long generations, for example 16k to 32k tokens with thinking on, the training forward/backward becomes the memory peak of an Automodel policy worker. These settings lower it:

| Key | Default | Effect |
|-----|---------|--------|
| `policy.automodel_cfg.offload_optimizer_in_train` | `false` | `train()` moves the optimizer state to CPU before each global batch's forward/backward and back to the GPU for the optimizer step. The copies are exact, so training results do not change. Each global batch pays one device-to-host and one host-to-device copy of the state. As without this key (`prepare_for_training` already moves the state to the GPU), PyTorch `Adam` and `AdamW` without `fused` or `capturable` then keep each parameter's step count on the GPU, so each optimizer step syncs with the GPU once per parameter tensor. |
| `policy.automodel_cfg.env_vars.PYTORCH_CUDA_ALLOC_CONF` | unset | `per_process_memory_fraction:<f>` caps PyTorch's caching allocator at that fraction of device memory, so NCCL buffers and the CUDA context, which allocate outside it, keep the rest. An allocation past the cap raises a PyTorch out-of-memory error. |
| `policy.logprob_chunk_size` | unset | Computes log probabilities in sequence chunks instead of holding the full-sequence logits in float32. The log-probability passes (previous and reference policy) always chunk. The training loss chunks only with `automodel_cfg.tensor_parallel_size: 1`, plain (non-DTensor) logits, a log-probability loss (for example GRPO without `opd_full`, SFT, DPO) and no top-k/top-p filtering (`policy.generation.top_k`, `top_p`); otherwise it still holds the full-sequence logits in float32. |

```yaml
policy:
  logprob_chunk_size: 2048
  automodel_cfg:
    offload_optimizer_in_train: true
    env_vars:
      PYTORCH_CUDA_ALLOC_CONF: "per_process_memory_fraction:0.85"
```

- `offload_optimizer_in_train` helps most on non-colocated runs, where nothing else moves the optimizer state off the GPU. Colocated runs already offload it for generation and restore it before training, so there the key adds its copies on top of those.
- `offload_optimizer_in_train` cannot be combined with `cpu_offload: true`, which already keeps the optimizer state on CPU. It is not supported for the PPO value model or with SingleController, which trains through the split step API.
- `per_process_memory_fraction:0.85` leaves about 12 GiB of an 80 GB H100 outside PyTorch's pool. Join it to other allocator options with a comma, for example `expandable_segments:True,per_process_memory_fraction:0.85`. See [the PyTorch allocator options](https://docs.pytorch.org/docs/2.13/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf).
