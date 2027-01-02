---
title: "Weight Refit: Choosing a Transport"
---
Weight refit copies updated policy weights into the rollout model. Choose the topology first, then select one transport with `policy.generation.refit_transport`.

## Pick a Transport

| Topology | `refit_transport` | Transport | Use when |
|---|---|---|---|
| `colocated.enabled: true` | `null` | CUDA IPC | Policy and rollout workers share GPUs; vLLM and TensorRT-LLM use ZMQ plus CUDA IPC handles and SGLang uses Ray CUDA IPC. |
| `colocated.enabled: true` | `mcore` | MCore wake-reshard | Megatron policy and generation share GPUs. |
| `colocated.enabled: false` | `null` | NCCL broadcast | vLLM, TensorRT-LLM, and Megatron use the default full-weight collective; SGLang uses its own weight-update group. |
| `colocated.enabled: false` | `mcore` | MCore native refit | Megatron policy sends directly to Megatron generation through an MCore copy service. |
| `colocated.enabled: false` | `nccl_reshard` | NCCL reshard | Provides the best performance for large models (&gt;100s B models). |
| `colocated.enabled: false` | `vllm_zmq_sparse` | Sparse delta over ZeroMQ | The link is bandwidth-limited and workers can reach a relay over TCP. |
| `colocated.enabled: false` | `vllm_s3_sparse` | Sparse delta through S3 | Workers communicate through shared object storage. |
| `colocated.enabled: false` | `nixl` | NIXL checkpoint engine | The cluster has a fast UCX/RDMA fabric for full-weight refit. |

`null` is the default. For non-colocated Megatron generation it selects the packed collective; Megatron's native refit must be selected explicitly with `mcore`. The sparse transports read only `refit_cfg.sparse`; NIXL reads only `refit_cfg.nixl`. Because one selector chooses the transport, sparse delta and NIXL cannot both be active.

## vLLM Reload API

For generic non-colocated vLLM refit using the default NCCL transport, set `policy.generation.vllm_cfg.refit_with_reload_api: true` to install refitted weights through vLLM's native `reload_weights` API. The flag is off by default.
Use this path when vLLM's post-load processing is required after every refit, for example `flashinfer_trtllm` MoE models where `process_weights_after_loading` reshapes expert weight buffers.

Per-token NVFP4 rollout (`policy.generation.nvfp4_pertoken_rollout.enabled: true`) uses vLLM's native `reload_weights` API automatically over the default transport (`refit_transport: null`) regardless of `refit_with_reload_api` — over CUDA IPC when colocated and over NCCL when non-colocated.

Early measurements from this PR show that reload refit can be faster for Llama 8B and Qwen3 32B, while Qwen3 30B-A3B was about 44% slower. MXFP8 reload refit was about 2x slower in the measured run and used higher peak memory. Leave additional KV-cache headroom for MXFP8, for example by lowering `policy.generation.vllm_cfg.gpu_memory_utilization`.

The generic `refit_with_reload_api` flag currently supports only `policy.generation.backend: vllm`, `policy.generation.colocated.enabled: false`, and `policy.generation.refit_transport: null`. It is explicitly unsupported with `nccl_reshard`, ModelOpt fake quantization (`policy.generation.quant_cfg`), sparse refit transports, and checkpoint-engine/NIXL transports. Eagle/MTP draft weights refitted from the trainer are not supported yet; use the legacy loader for those cases.

ModelOpt real-quant rollout (`policy.generation.real_quant: true`) passes canonical packed tensors and their scales directly to this API, without the legacy FP8 conversion. Its collective receiver uses one stream so deferred layer loading can safely consume tensors from earlier transfer batches.

## Constraints

| Transport | Generation backend | Policy backend | Quantization and MoE |
|---|---|---|---|
| Colocated CUDA IPC | vLLM, TensorRT-LLM, or SGLang | Automodel or Megatron | Uses the generation backend's standard loader. Per-token NVFP4 rollout (`nvfp4_pertoken_rollout`) automatically uses vLLM's native `reload_weights` API over CUDA IPC. |
| NCCL | vLLM, TensorRT-LLM, or Megatron | Automodel or Megatron | Uses the standard full-weight loader. |
| NCCL + reload API | vLLM | Automodel or Megatron | Default non-colocated NCCL only. Per-token NVFP4 rollout (`nvfp4_pertoken_rollout`) enables this path automatically; generic `refit_with_reload_api: true` rejects colocated refit, `nccl_reshard`, sparse delta, NIXL/checkpoint-engine transports, ModelOpt fake quantization (`quant_cfg`), and Eagle/MTP trainer-refit draft weights. ModelOpt real quant uses canonical policy-exported tensors and requires Megatron. |
| MCore native refit | Megatron | Megatron | Supports MCore's configured copy-service backend. |
| SGLang NCCL weight-update group | SGLang | Automodel or Megatron | Trainer rank 0 broadcasts finalized HF tensors to the engine leaders. |
| NCCL reshard | vLLM, Megatron or TensorRT-LLM | Megatron | Supports BF16 and the documented FP8/MXFP8 combinations; see the [NCCL Reshard Refit design](/design-docs/nccl-reshard-refit). TensorRT-LLM moves only routed MoE experts shard-to-shard and needs pure expert parallelism (`moe_expert_parallel_size == tensor_parallel_size`, generation PP 1) on every engine role, with no expert load balancer; models with dense MLP layers or expert TP use the default NCCL transport (generation-side expert TP support is tracked in [#5131](https://github.com/NVIDIA-NeMo/RL/issues/5131)). Example: [`grpo-qwen3.5-35ba3b-4n4g-megatron-trtllm-mxfp8-noncolocated-reshard.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-4n4g-megatron-trtllm-mxfp8-noncolocated-reshard.yaml). |
| NCCL reshard | SGLang | Megatron | Experimental dense Qwen2 BF16 on one engine within one node. Requires generation PP=EP=DP=1 and disabled memory offload and fault tolerance. |
| Sparse delta | vLLM | Megatron | BF16/FP16, unquantized rollout only. |
| NIXL, full weights | vLLM | Automodel or Megatron | Supports the standard full-weight FP8 loader. Automodel FP8 KV-cache scale transfer is not yet supported. |
| NIXL, sharded experts | vLLM | Automodel or Megatron | Unquantized BF16/FP16 Triton MoE only; FP8/MXFP8 and dynamic expert placement are rejected. |

Non-colocated SGLang generation is supported with Automodel or Megatron policies and `refit_transport: null`, or with a Megatron policy and `refit_transport: nccl_reshard` (experimental; see the NCCL reshard row above). With `null`, it creates its own NCCL weight-update group. The NIXL restrictions are on the generation backend; both Megatron and Automodel policy workers can send weights. Sparse delta is currently limited to GRPO. NIXL is initialized by the GRPO and distillation setup paths; PPO currently requires colocated generation.

## Refit Performance Options

These options are optional. Enable one only after you measure its effect on your refit workload.

| Option | Applies to | Effect |
|---|---|---|
| `policy.generation.vllm_cfg.refit_prequantize` | Megatron policy with MXFP8 vLLM rollout | Quantizes supported weights before transfer. See [Optional trainer-side MXFP8 refit](/development/fp8#optional-trainer-side-mxfp8-refit) for requirements and exclusions. |
| `policy.refit_buffer_size_gb` | Refit paths that stage weights in buffers | Sets a fixed buffer size in GiB. NCCL broadcast uses the same size on both sides to keep chunk boundaries equal. |

### TensorRT-LLM Routed-Expert FP8

TensorRT-LLM supports online block-FP8 refit for MoE rollouts. Policy training remains in BF16, and this setting does not change optimizer-state precision. During each refit, NeMo RL converts weights to E4M3 with 128x128 blocks and FP32 scales. Only the routed-expert weights are converted; attention, routers, shared experts, embeddings, and the output head remain in BF16.

This path starts from a BF16 policy checkpoint. Direct loading of a pre-quantized ModelOpt FP8 checkpoint is outside its scope.

Enable the path with:

```yaml
policy:
  generation:
    trtllm_cfg:
      precision: fp8
```

Supported models are Qwen3.5 MoE (`qwen3_5_moe`) and Qwen3 MoE (`qwen3_moe`); setup fails for any other model type. The path quantizes routed-expert weights, either fused (`mlp.experts.gate_up_proj` / `down_proj`, the Qwen3.5 layout) or per-expert (`mlp.experts.{i}.{gate,up,down}_proj.weight`, the Qwen3 MoE layout).
Setup also fails if no routed-expert weight is found, or if the model has dense MLP weights that would stay BF16. Supporting another model means extending the routed-expert name patterns in `quantization/fp8.py`.

Verified end to end: Qwen3.5 MoE with MXFP8 (`Qwen/Qwen3.5-35B-A3B-Base` and `Qwen/Qwen3.5-397B-A17B`).

NeMo RL initializes the TensorRT-LLM model with `load_format` set to `dummy`, then populates it from the first BF16 policy refit. By default (`is_mx: false`), the TensorRT-LLM MoE backend (`moe_config.backend: TRTLLM`) is required to preserve FP32 block scales; MXFP8/E8M0 scales are not used.

#### MXFP8 variant

Set `is_mx: true` to quantize routed experts to MXFP8 (E4M3 weights with UE8M0 1x32 block scales) instead of 128x128 block-FP8 with FP32 scales:

```yaml
policy:
  generation:
    trtllm_cfg:
      precision: fp8
      is_mx: true
```

This selects the CUTLASS MoE backend (the default) or the CuTe DSL backend (`moe_config.backend: CUTEDSL`, for Rubin) instead of the `TRTLLM` backend that block-FP8 uses; any other backend fails at setup. MXFP8 also constrains which GPUs it can run on: TensorRT-LLM's CUTLASS MoE gates `QuantAlgo.MXFP8` on `sm_constraint in {100, 103}`, so it does not run everywhere the default block-FP8 path does.

The installed TensorRT-LLM must provide the incremental-refit lifecycle APIs `begin_update_weights`, `finalize_update_weights`, `abort_update_weights`, and `WorkerExtension.finalize_weight_update`. NeMo RL fails during setup if any of the three model-loader hooks is missing; `finalize_weight_update` is called directly and is not checked up front.

## Minimal Configuration

Colocated vLLM, TensorRT-LLM, and SGLang refit need no transport configuration:

```yaml
policy:
  generation:
    colocated:
      enabled: true
    refit_transport: null
```

For non-colocated NCCL, change the topology and leave the selector unset:

```yaml
policy:
  offload_policy_before_refit: false
  generation:
    colocated:
      enabled: false
    refit_transport: null
```

Large quantized exports can temporarily need more memory than training itself.
Set `offload_policy_before_refit: true` to drop completed gradient buffers before the collective export. The same lifecycle can also move the optimizer and clear Transformer Engine workspaces:

```yaml
policy:
  offload_policy_before_refit: true
  offload_optimizer_for_refit: true
  megatron_cfg:
    fp8_cfg:
      enabled: true
      force_clear_fp8_caches: true
  generation:
    colocated:
      enabled: false
    refit_transport: null
```

This option requires the Megatron policy backend. It applies to non-colocated vLLM and TensorRT-LLM collective and `nccl_reshard` transports, plus non-colocated Megatron generation. Unsupported combinations fail during synchronizer setup. It is disabled by default because CPU offload adds transfer overhead when the export already fits in trainer GPU memory.

For native MCore refit, select it explicitly:

```yaml
policy:
  generation:
    backend: megatron
    refit_transport: mcore
    mcore_generation_config:
      refit_backend: nccl  # gloo | nccl | nccl_m2n (nvshmem is broken; see #3646)
```

For NCCL reshard with Megatron policy training and vLLM generation:

```yaml
policy:
  generation:
    colocated:
      enabled: false
    refit_transport: nccl_reshard
```

For NCCL reshard with Megatron policy training and TensorRT-LLM generation (routed MoE experts only; every engine role must be pure expert parallel):

```yaml
policy:
  megatron_cfg:
    expert_tensor_parallel_size: 1
  generation:
    backend: trtllm
    refit_transport: nccl_reshard
    colocated:
      enabled: false
    trtllm_cfg:
      tensor_parallel_size: 4
      moe_expert_parallel_size: 4   # must equal tensor_parallel_size
```

With vLLM, TensorRT-LLM, or Megatron generation, `offload_policy_before_refit` also works with this transport. The reshard moves only parameters, so releasing gradient buffers, optimizer state, and caches before transfer is safe.

For experimental SGLang NCCL reshard, use dense Qwen2 BF16 weights with Megatron training and one rollout engine. Keep the engine within one node and disable memory offload and fault tolerance:

```yaml
policy:
  precision: bfloat16
  generation:
    backend: sglang
    refit_transport: nccl_reshard
    colocated:
      enabled: false
    sglang_cfg:
      tp_size: 2
      pp_size: 1
      ep_size: 1
      dp_size: 1
      quantization:
        scheme: bf16
      sglang_server_config:
        num_gpus: 2
        needs_offload: false
        pause_generation_mode: abort
      sglang_fault_tolerance_config:
        use_fault_tolerance: false
```

SGLang's optimized path rejects MoE and quantized weights. A failed transfer latches a terminal error on the controller so generation stays paused until the run is restarted; if the failure occurs inside SGLang's custom loader, the SGLang engine process also exits.

With `refit_transport: nccl_reshard`, the default transfer uses the Python implementation and logs `reshard path: xferdtensor_python (exact-transfer)`.
To use native NCCL, set `NRL_XFERDTENSOR_NCCL=1` on both the Megatron and SGLang workers and leave `NRL_XFERDTENSOR_PYTHON` and `NRL_XFERDTENSOR_GOLDEN` unset. Verify that the refit logs `reshard path: real nccl.m2n.reshard`.
Both worker environments get `nccl-extensions==0.1.0` from the base dependencies. The lockfile pins NCCL 2.30.7. NeMo RL enables the symmetric-memory allocator before initializing the communicators.

For sparse delta, select one data plane and configure its scope:

```yaml
policy:
  generation:
    colocated:
      enabled: false
    refit_transport: vllm_zmq_sparse  # or vllm_s3_sparse
    refit_cfg:
      sparse:
        delta_compression:
          encoding: xor
        storage:
          s3_bucket: null  # required for vllm_s3_sparse
```

For NIXL, select the checkpoint engine and configure its scope:

```yaml
policy:
  generation:
    colocated:
      enabled: false
    refit_transport: nixl
    refit_cfg:
      nixl:
        update_weights_bucket_memory_ratio: 0.05
        device: cuda
        backend_name: UCX
        release_after_refit: false
        shard_expert_weights: false
```

## Learn More

- [NCCL Reshard Refit](/design-docs/nccl-reshard-refit) describes its requirements, architecture, and shard-to-shard transfer.
- [Sparse Delta Refit](/design-docs/sparse-delta-refit) explains baseline, compression, ZeroMQ, and S3 behavior.
- [Checkpoint-Engine Refit](/guides/checkpoint-engine-refit) covers NIXL setup, performance tuning, FP8, sharded experts, and fault tolerance.
- [Checkpoint Engines](/design-docs/checkpoint-engines) describes the checkpoint-engine protocol and implementation.
- [Training and Generation Backends](/about/backends) summarizes backend compatibility.

