---
title: "Training Backends"
---
NeMo RL supports multiple training backends to accommodate different model sizes and hardware configurations.

## Available Backends

- [**Automodel**](https://github.com/NVIDIA-NeMo/Automodel) - Accelerated PyTorch training with improved memory efficiency (PyTorch-native TP, SP, CP, EP, and FSDP2)
- **Megatron** - NVIDIA's high-performance training framework for scaling to large models (&gt;100B parameters).

## Supported Input Checkpoint Format

At this time, NeMo RL only supports Hugging Face checkpoints as inputs to the training scripts. This applies to both the `Automodel` backend and the `Megatron` backend.

* `Automodel` uses the Hugging Face checkpoint both to initialize the training backend and to configure `vllm`, ensuring the model implementations match exactly. This is crucial for correctness.
* `Megatron` also uses the Hugging Face checkpoint to configure `vllm`, and performs a one-time conversion to a Megatron-format checkpoint to initialize the training backend.

If you would like to see direct support for Megatron checkpoints, please share your use case on https://github.com/NVIDIA-NeMo/RL/issues/671.

## Backend Selection

The training backend is automatically determined based on your YAML configuration settings. Here's how to configure each backend.

### Megatron Backend
To enable Megatron-based training:

1. Initialize the NeMo and Megatron submodules by running `git submodule update --init --recursive`
2. Add the `megatron_cfg` key to your policy configuration.
3. Set `policy.megatron_cfg.enabled=True`.
4. Refer to [examples/configs/grpo_math_1B_megatron.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_megatron.yaml) for a complete configuration example.

_Note_: When using Megatron, the optimizer and learning rate schedule are configured through `policy.megatron_cfg.optimizer` and `policy.megatron_cfg.scheduler`, respectively.

Model-provider options that do not have a dedicated NeMo RL config field can be passed directly to the Megatron Bridge model config through `policy.megatron_cfg.model_overrides`:

```yaml
policy:
  megatron_cfg:
    enabled: true
    model_overrides:
      masked_softmax_fusion: false
```

NeMo RL merges these values into a newly constructed model provider before Megatron Bridge finalizes or instantiates it. That provider is also the model config persisted in checkpoint `run_config.yaml` files. Unknown provider fields fail during setup with their full config path.

`model_overrides` is only for model-provider fields without a first-class NeMo RL setting. A key that duplicates another `megatron_cfg` field is rejected; set the first-class field directly instead. Valid fields, values, and nesting are defined by the provider in the installed Megatron Bridge version. Nested dictionaries follow the hierarchy of nested model-config objects. NeMo RL-specific settings such as optimizer, scheduler, checkpointing, and environment variables remain under their existing `megatron_cfg` sections.

#### Out-of-tree model bridges

Megatron Bridge resolves a model through bridges registered at import time and has no plugin auto-discovery, so a bridge defined outside the package is invisible unless something imports it first. List the modules that register yours in `policy.megatron_cfg.bridge_plugins`:

```yaml
policy:
  megatron_cfg:
    enabled: true
    bridge_plugins:
      - my_bridges.llama_variant
```

These are dotted module paths, not file paths — the difference from `policy.generation.vllm_cfg.reasoning_parser_plugin`, which takes a file. Each must be importable from the process that resolves the model: the Megatron policy or value worker, which is a Ray actor rather than the driver, so the module has to be installed in the worker environment or reachable inside the Ray working directory. A PPO value model reads its own `value.megatron_cfg.bridge_plugins`. A module that cannot be imported fails at setup naming the config key; one that imports but registers nothing surfaces later as the ordinary unsupported-architecture error.

`examples/converters/convert_megatron_to_hf.py` and `convert_megatron_to_hf_gpu.py` read the same key from the run's saved config, so a checkpoint trained with a custom bridge converts back to Hugging Face without extra flags. `convert_lora_to_hf.py` does not read the run's config; pass the same modules with `--bridge-plugins`.

#### Fine-grained activation CPU offload

Fine-grained activation offloading asynchronously moves selected module-input activations to CPU between forward and backward passes to reduce peak GPU memory. It is distinct from `optimizer_cpu_offload`, which moves optimizer states rather than activations. The following dense-model configuration is runnable with the Megatron backend; `core_attn` and `attn_proj` are appropriate for a dense Qwen model, and `attn_proj` must be paired with `core_attn`.

```yaml
policy:
  megatron_cfg:
    enabled: true
    cuda_graph_impl: transformer_engine
    env_vars:
      NVTE_CPU_OFFLOAD_V1: "1"
    fine_grained_activation_offloading: true
    offload_modules: ["core_attn", "attn_proj"]
```

Activation offloading requires the Transformer Engine model implementation.
CUDA graphs are optional; this example was validated with Transformer Engine CUDA graphs. If graphs are enabled, pinned MCore permits `transformer_engine` or `full_iteration` for this dense module pair, but only the former is validated here. `local` CUDA graphs support only partial MoE offload (`expert_fc1`, `moe_act`, and `fused_group_mlp`). With the default `cuda_graph_impl: none`, no graph-specific restriction applies.

Supported module names are `attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act`, and `fused_group_mlp`.
The last three are MoE-specific. `fused_group_mlp` requires the Transformer Engine op fuser and cannot be combined with `expert_fc1` or `moe_act`.

Activation checkpointing is not blanket-incompatible with fine-grained activation offload. However, selective recomputation of the whole MoE module (`recompute_modules: ["moe"]`) conflicts with MoE-internal offload modules (`expert_fc1`, `moe_act`, or `fused_group_mlp`), and layer-level `cpu_offloading` conflicts with fine-grained activation offload. Megatron Bridge/Megatron-Core setup validation owns the exact compatibility checks for the pinned versions.

Offloading saves GPU memory but adds CPU transfer and synchronization work, so benchmark the memory and throughput tradeoff for the target model, sequence length, hardware, and parallelism configuration.

#### Optimizer CPU Offload

The Megatron backend can use Megatron Core's `HybridDeviceOptimizer` to keep a fraction of optimizer state and optimizer computation on CPU:

```yaml
policy:
  megatron_cfg:
    optimizer:
      optimizer_cpu_offload: true
      optimizer_offload_fraction: 0.5
      overlap_cpu_optimizer_d2h_h2d: true
```

`optimizer_offload_fraction` must be greater than `0` and at most `1`. A value of `1.0` fully offloads the optimizer; smaller values trade less GPU memory savings for more GPU-resident optimizer work. Optimizer CPU offload requires `use_distributed_optimizer: true`; the non-distributed mixed-precision wrapper is incompatible with the hybrid optimizer's parameter mapping. The pinned Megatron Core version supports optimizer CPU offload only with Adam and SGD.
Enabling `overlap_cpu_optimizer_d2h_h2d` lets Megatron Core overlap optimizer state transfers with CPU optimizer updates. At high offload fractions, CPU Adam can dominate iteration time; enable this overlap to hide D2H and H2D transfers behind the CPU optimizer step.

Megatron Core owns optimizer state placement while this mode is enabled, so NeMo RL does not run its generic per-phase optimizer move during colocated training and generation. With fractional offload, the non-offloaded optimizer state remains GPU resident; choose a fraction that leaves enough GPU memory for the colocated generation backend. Optimizer CPU offload is independent of activation CPU offload.

#### Manual garbage collection

Python's automatic garbage collector runs a full (generation-2) collection on whichever process crosses its allocation threshold first. In a multi-rank Megatron job that rank stops for the length of the collection, and every other rank waits for it at the next collective. With many ranks, these unaligned pauses add up: on a 32-node SFT run, collections of about 1 s landed on up to 90 of 128 ranks at different points of one step, stretching 66 s steps to 75-85 s.

`manual_gc` mirrors Megatron-LM's option of the same name. The Megatron policy workers turn automatic garbage collection off at the end of worker setup and run a full collection on every rank together, once every `manual_gc_interval` optimizer steps:

```yaml
policy:
  megatron_cfg:
    manual_gc: true
    manual_gc_interval: 10  # optimizer steps between collections
```

- `manual_gc_interval` must be a positive integer when `manual_gc` is `true`; anything else is rejected at worker setup. NeMo RL has no counterpart to Megatron-LM's collections around evaluation, so without an interval nothing would ever collect.
- The interval counts optimizer steps on both training paths: the monolithic `train()` used by SFT, DPO and RM (one optimizer step per global batch), and the split-step API used by the single controller (`finish_train_step`).
- Model, optimizer and checkpoint setup run with automatic collection on; the first manual collection, at the end of setup, frees their garbage.
- Processes forked from the worker, such as data loader workers, get automatic collection back.
- For PPO, the Megatron value workers have the same stall and take the same keys under `value.megatron_cfg`; set them there separately.
- Distillation teachers never run a training step, so they do not inherit the student's `manual_gc`, and setting it in a teacher's `megatron_cfg_overrides` is rejected.

Choosing the interval is a trade between step-time consistency and host memory.
Reference counting still frees most objects immediately; only garbage held in reference cycles waits for the next collection, so host memory grows between collections by however much cyclic garbage a step creates. Each manual collection also costs about as much as one automatic full collection did, just on every rank at the same point. Start with `10`, then compare runs with `manual_gc` off and on: mean and p99 step time, and the peak host RSS of the policy workers. Raise the interval if the collection time is visible in every tenth step; lower it if host memory keeps climbing. The option only changes the Megatron workers that train; vLLM and other actors keep the default collector.

### Automodel Backend
To enable Automodel training:

1. Set `policy.automodel_cfg.enabled=True`.
2. Refer to [examples/configs/grpo_math_1B.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B.yaml) for a configuration example.

For multi-node runs, set `policy.automodel_cfg.dp_replicate_size > 1` to enable Hybrid Sharded Data Parallel (HSDP). This keeps FSDP collectives intra-node and only replicates gradients across nodes. See [HSDP (`dp_replicate_size`)](/design-docs/automodel-parallel-plan#hsdp-dp_replicate_size).

## Configuration Examples

For comprehensive examples of each algorithm and backend, see the [examples/configs/recipes/llm](https://github.com/NVIDIA-NeMo/RL/tree/main/examples/configs/recipes/llm) folder. This directory contains ready-to-use configurations for various supported combinations.

## Megatron Configuration

The Megatron backend requires a checkpoint directory for storing converted Hugging Face model weights in Megatron format. This directory must be accessible from all nodes in your distributed training setup.

Each conversion is stored in `<model>__mbridge_<version>` under this directory. When Megatron-Bridge is a git checkout with its own `.git` (such as the repo's submodule), `<version>` is the Bridge release and short commit (for example `Qwen/Qwen3-8B__mbridge_0.9.0_c945132`), so moving to another Bridge commit converts the model again instead of loading a checkpoint written by an older Bridge, whose weight names may differ. Otherwise (for example in a code snapshot or a pip install) `<version>` is the release alone, and Bridge commits within one release share a conversion. Directories left by older Bridge versions are not removed automatically.

### Environment Variable Priority (Highest to Lowest) ###

1. **`NRL_MEGATRON_CHECKPOINT_DIR`** - The custom checkpoint directory path.
2. [RECOMMENDED] **`HF_HOME/nemo_rl`** - Uses the Hugging Face cache directory, if available.
3. **`~/.cache/huggingface/nemo_rl`** - The default fallback location.

### Configuration Examples ###

```bash
# Option 1: Set custom checkpoint directory
export NRL_MEGATRON_CHECKPOINT_DIR="/shared/nfs/checkpoints/megatron"

# Option 2: Use HuggingFace home directory (recommended for shared setups)
export HF_HOME="/shared/nfs/huggingface"
# This will use /shared/nfs/huggingface/nemo_rl

# Option 3: Use default (no environment variables needed)
# Uses ~/.cache/huggingface/nemo_rl
```

### Best Practices ###

- **Mount the checkpoint directory**: If you are using Docker, make sure the Megatron checkpoint path is covered by `-v`/`--mount`. Similarly, if you are using SLURM+pyxis, ensure `--container-mounts` includes this path.
- **Use shared storage**: Ensure the checkpoint directory is accessible from all nodes (e.g., NFS, shared filesystem).
- **Prefer HF_HOME**: If you already have `HF_HOME` mounted across nodes, this reduces the number of environment variables to manage.
- **Sufficient space**: Ensure adequate disk space for the converted model checkpoints.

### Force Reconvert

By default, NeMo RL skips the HF → Megatron conversion if a converted checkpoint already exists at the target path. If you need to force a fresh conversion (e.g., after updating megatron-bridge or changing `hf_config_overrides`), set the following option in your config:

```yaml
policy:
  megatron_cfg:
    force_reconvert_from_hf: True  # Default: False
```

This is equivalent to deleting the converted checkpoint directory and rerunning — the old checkpoint will be overwritten with a freshly converted one.

### Parallel Checkpoint Reads ###

When Megatron loads a `torch_dist` checkpoint from a local or shared filesystem, each rank reads its checkpoint files with several threads instead of PyTorch's single stream. This roughly halved per-rank read time in our measurements. The example configs turn it on with 4 threads; set it to 1 to use PyTorch's reader:

```yaml
policy:
  megatron_cfg:
    checkpoint:
      parallel_read_threads: 4  # 1 = off
```

- Only Megatron `torch_dist` loads from a filesystem path use it; `msc://` checkpoints and the Automodel backend keep PyTorch's reader.
- Peak host memory per rank grows to about 1 GiB of read-ahead plus twice the largest checkpoint item.
- It replaces PyTorch's `FileSystemReader.read_data`, checked against the version in torch 2.11 to 2.13. If a torch upgrade changes that function, setup fails with a message to set `parallel_read_threads: 1` or update `nemo_rl/models/megatron/ckpt_parallel_read.py`.
