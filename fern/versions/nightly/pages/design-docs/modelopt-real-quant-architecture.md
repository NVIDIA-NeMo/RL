---
title: "ModelOpt Real-Quant Refit Architecture"
---
NeMo RL can train a ModelOpt-quantized Megatron policy while vLLM runs native real-quant kernels for rollout generation. Each refit exports the current policy into ModelOpt's canonical Hugging Face schema and loads those tensors into the existing vLLM engine without writing an intermediate checkpoint.

## Relationship to NeMo RL

Real-quant refit extends the standard policy-generation workflow. Algorithms continue to use the existing policy and generation interfaces. BF16 and fake-quantized weight updates keep their existing behavior.

This design builds on:

- [Design and Philosophy](/design-docs/design-and-philosophy), which defines NeMo RL's controller, worker, isolation, and communication model;
- [Generation Interface](/design-docs/generation), which defines generation backends and their weight-update lifecycle; and
- [Quantization-Aware RL](/guides/quantization-aware-rl), which documents configuration and validated recipes.

## Canonical Contract

The online path emits loader-equivalent artifacts using ModelOpt Hugging Face packing semantics:

- canonical Hugging Face parameter names;
- packed weight tensors;
- format-owned sidecar tensors; and
- a canonical `quantization_config`.

The sidecar schema is open-ended. NeMo RL and Megatron-Bridge do not maintain a format-specific list of scale names or packing rules.

Dense tensors use the ordinary ModelOpt Hugging Face representation. For a grouped Hugging Face MoE mapping, online refit may use canonical per-expert names accepted by the native loader while offline export retains one grouped tensor.

| Component | Responsibility |
|---|---|
| ModelOpt | Quantizer state, packing, scales, sidecars, and canonical quantization configuration |
| Megatron-Bridge | TP/PP/EP topology, fused-weight decomposition, logical Hugging Face weights, and parameter names |
| NeMo RL | Policy-first startup, configuration transfer, tensor transport, and refit lifecycle |
| vLLM | Native ModelOpt loading, runtime layouts, post-load processing, and kernel selection |

## Startup

Real quantization requires policy-first startup:

1. Construct and calibrate the Megatron policy.
2. Build the canonical ModelOpt Hugging Face quantization configuration.
3. Verify that policy ranks produced the same configuration.
4. Pass it to vLLM through `hf_overrides.quantization_config`.
5. Construct vLLM with its native ModelOpt loader.

The configuration is immutable for the lifetime of the vLLM engine. Changing the quantization recipe requires rebuilding the engine.

## Refit

For each refit, Megatron-Bridge reconstructs one logical Hugging Face weight from its distributed Megatron representation. ModelOpt captures current quantizer state, applies the same merge or selection operation as the weight, and emits the packed weight plus its sidecars. NeMo RL transports those named tensors without interpreting their format.

Real-quant parameters have already been transformed into inference layouts, so IPC and collective refits use vLLM's native layerwise reload lifecycle:

1. `initialize_layerwise_reload()` restores loadable checkpoint-form state.
2. The native vLLM model loader consumes the canonical tensors. vLLM rebuilds a layer's runtime layout and kernels as soon as all of the layer's tensors have arrived.
3. `finalize_layerwise_reload()` rebuilds any layer still waiting for tensors.
4. NeMo RL synchronizes before transport storage can be reused.

Initialization invalidates the previous runtime layout. A failed native reload therefore makes that generation worker unusable. Native reload may retain loader inputs until a later batch completes a layer, so NeMo RL hands vLLM independently owned copies rather than views into reusable transport buffers.

vLLM registers input scales on W4A16 layers (`input_scale` on linear layers, `w13_input_scale` and `w2_input_scale` on MoE layers) that weight-only exports never send. Counted, they would keep every W4A16 layer, and its retained inputs, waiting until finalization. After vLLM records its reload metadata, the generation worker excludes these scales from vLLM's per-layer count, so W4A16 layers are rebuilt as their weights arrive. Export and transport stay format-independent.

## Formats

The architecture is format-neutral. Runtime support is the intersection of:

1. formats exported by ModelOpt's functional export API; and
2. canonical ModelOpt formats accepted by the pinned vLLM version.

This permits mixed real-quant and unquantized leaves, and mixed real-quant formats when vLLM supports the complete fused-layer combination. NeMo RL does not translate unsupported schemas. vLLM may reject an unsupported combination or select an unquantized fallback, so native-method inspection is required before a schema is considered qualified.

The following schema support was source-checked against the pinned [vLLM 0.35.0 ModelOpt loader](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/modelopt.py).
These entries describe loader support, not end-to-end refit validation. Recheck native methods when using another version:

| ModelOpt format | Uniform schema | Inside `MIXED_PRECISION` |
|---|---:|---:|
| `FP8`, `NVFP4`, `W4A16_NVFP4`, `MXFP8` | Supported | Supported |
| `FP8_PER_CHANNEL_PER_TOKEN` | Dense linear layers only; **not MoE** | Dense linear layers only; **not MoE** |
| `FP8_PB_WO` | Dense linear layers only; **not MoE** | Supported; block-FP8 MoE layers must share one group size |
| `MXFP4`, `W4A8_MXFP4_FP8`, `W4A8_NVFP4_FP8` | **Not supported** | **Not supported** |

These limits apply to the ModelOpt schema used by this refit path, not to ModelOpt export or every vLLM quantization loader. ModelOpt's [generic exporter](https://github.com/NVIDIA/Model-Optimizer/blob/3c815f8db9717cb7f4cf44821e8e395edbb24c2b/modelopt/torch/export/quant_utils.py) supports MXFP4 beyond GPT-OSS, but the pinned vLLM ModelOpt loader does not consume that format. ModelOpt's separate [GPT-OSS MXFP4 weight-only conversion example](https://github.com/NVIDIA/Model-Optimizer/tree/3c815f8db9717cb7f4cf44821e8e395edbb24c2b/examples/gpt-oss#deployment) emits a different checkpoint schema (`quant_method: "mxfp4"`) for vLLM's GPT-OSS loader; it does not establish generic ModelOpt MXFP4 refit support.

NVFP4 W4A4 and W4A16 are supported recipe examples, not downstream mode branches; the only W4A16-specific step is the reload count adjustment described in [Refit](#refit). See [Quantization-Aware RL](/guides/quantization-aware-rl) for their current validation status.

## Configuration

`policy.quant_cfg` is the only source of the real-quant rollout schema. Do not set a generation-side fake-quant recipe:

```yaml
policy:
  quant_cfg: examples/modelopt/quant_configs/nvfp4_a16_mlp_only.yaml

  generation:
    backend: vllm
    quant_cfg: null
    real_quant: true
```

## Native KV-cache refit

The policy's canonical ModelOpt metadata selects symmetric FP8 or NVFP4 KV storage, including KV-only recipes with unquantized weights. ModelOpt owns calibrated and constant-amax scale semantics. Bridge attaches Q/K/V deployment scales to their existing QKV conversion groups; NeMo RL uses the same weight transport and native vLLM reload, with no separate scale registry or tensor channel.

At refit setup, every rollout rank validates its mapped attention-scale coverage, so a bad plan fails before any transfer. After reload, ranks check stable native buffer addresses and that vLLM's processed scales are finite and positive, then agree on graph invalidation. Changed scales clear cached attention launch coefficients and recapture native graphs with weights and KV awake. Attention/output quantization fusion also caches a weight-side output scale, so it requires invalidation after every complete refit. Other unchanged-scale refits reuse graphs.

See the [usage and qualification limits](/guides/quantization-aware-rl#native-fp8-and-nvfp4-kv-caches).

## Limitations

- Real-quant rollout requires a Megatron policy and vLLM generation.
- Runtime support remains recipe-, model-, and pinned-vLLM-version specific.
- IPC and collective transports are supported. NIXL, custom checkpoint engines, `nccl_reshard`, and sparse-delta refit bypass the native layerwise lifecycle and are rejected.
- Native KV refit currently requires one KV format on every standard attention layer. This is a temporary limit: ModelOpt's functional export emits one model-wide KV format, and vLLM's ModelOpt loader does not read per-layer KV formats, although vLLM 0.35.0 can select the KV-cache dtype per layer.
- Native KV refit supports standard attention, not MLA. Learner P-QDQ remains deferred; native KV storage alone does not establish exact learner/inference attention parity.
- A partial refit requires generation-worker restart.

