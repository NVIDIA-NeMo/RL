---
title: "Quantization-Aware RL (QARL)"
---
Quantization-Aware RL (QARL) integrates [NVIDIA Model Optimizer (ModelOpt)](https://github.com/NVIDIA/Model-Optimizer) into the NeMo RL training loop, enabling quantization-aware training and generation for both GRPO and on-policy distillation workflows. QARL automatically quantizes a standard model at initialization, maintains quantizer state (amax values) throughout training, and transfers quantized state to vLLM during weight refit. By default, vLLM generation uses fake-quantized modules. Real-quant rollout instead exports the policy through ModelOpt's canonical Hugging Face schema and uses vLLM's native ModelOpt loader.

## Overview

In a standard NeMo RL loop, model weights are trained in full precision and refitted into vLLM for generation. QARL applies quantization-aware modules so that both the policy forward pass and rollout generation exercise quantized weights and, depending on the recipe, quantized activations. The policy backward pass remains in full precision, using the straight-through estimator to propagate gradients through the quantization nodes.

There are two vLLM rollout modes:

- **Fake-quant rollout**: vLLM receives folded full-precision weights and runs fake-quantized layers. This is the default when `policy.generation.quant_cfg` is set.
- **Real-quant rollout**: vLLM receives canonical packed weights and format-owned sidecars during every refit. Enable this with `policy.generation.real_quant: true`; `policy.quant_cfg` is the sole source of the rollout quantization format. ModelOpt owns packing and scale semantics, Megatron-Bridge owns distributed topology and Hugging Face naming, and vLLM selects the native runtime method.

Real-quant rollout is supported by the non-streaming GRPO and distillation entrypoints and by SingleController (`examples/run_single_controller.py`). SingleController GRPO has nightly coverage; SingleController PPO is covered by unit tests only. The legacy non-streaming PPO entrypoint rejects real-quant mode at setup. This restriction does not apply to fake quantization.

See [Verified Configurations](#verified-configurations) for the workflow + recipe combinations that have been empirically validated, and [Supported Quantization Formats](#supported-quantization-formats) for the full set of available formats. Results are recipe- and model-specific: the generic W4A4 `NVFP4_DEFAULT_CFG` has known GRPO convergence issues, while the routed-expert Qwen3 W4A4 real-quant recipe below completed the documented single-seed campaign.

## Worker Class Selection

`policy.worker_extension_cls_fqn` and `policy.generation.worker_extension_cls_fqn` select the policy and vLLM workers. When `quant_cfg` or `policy.generation.real_quant` is set, the FQN must match the ModelOpt worker for the selected backend (Megatron, or synchronous/asynchronous vLLM). An incompatible FQN raises an error naming the required class before workers are allocated. Custom subclasses are not accepted with quantization.

Existing recipes can continue to omit the field: initialization fills it into the config and warns with the selected FQN. Set that FQN explicitly to silence the warning; update it if you change backend or `vllm_cfg.async_engine`. Frozen non-colocated teachers clear the student's quantization and worker-extension settings and use the plain Megatron worker.

## Verified Configurations

The following table records prior recipe campaigns and the validation level reached. Real-quant results that predate the native vLLM loader migration require architecture-specific revalidation on the native path.

| Workflow | Quantization | Recipe | Status | Example Config |
|---|---|---|---|---|
| QA-Distillation | W4A4 | `NVFP4_DEFAULT_CFG` (NVFP4 weights + NVFP4 activations) | ✅ Converges | `examples/modelopt/qa_distillation_math_megatron.yaml` |
| QA-GRPO | W4A16 | `examples/modelopt/quant_configs/nvfp4_a16.yaml` (NVFP4 weights, native-dtype activations) | ✅ Converges | `examples/modelopt/qa_grpo_llama8b_megatron.v2.yaml` |
| QA-GRPO | W4A4 | `NVFP4_DEFAULT_CFG` | ⚠️ Known convergence issue | `examples/modelopt/qa_grpo_math_megatron.yaml` |
| QA-Distillation | W4A4 | `examples/modelopt/quant_configs/nano3_nvfp4_default.yaml` | ✅ Converges | `examples/modelopt/qa_distillation_nano3_megatron.yaml` |
| QA-GRPO | W4A16 | `NVFP4_MLP_WEIGHT_ONLY_CFG` | ✅ Smoke tested on MoE | `examples/modelopt/qa_grpo_qwen3_30ba3b_megatron.yaml` |
| QA-GRPO real quantization rollout | W4A16 | `examples/modelopt/quant_configs/nvfp4_a16_mlp_only.yaml` with `policy.generation.real_quant: true` | ✅ CI functional run (`tests/functional/modelopt_quant_rollout.sh`) | `examples/modelopt/qa_grpo_math_megatron.yaml` |
| QA-GRPO real quantization rollout | Mixed MXFP8/W4A16 | `examples/modelopt/quant_configs/mxfp8_attention_nvfp4_mlp.yaml` with `policy.generation.real_quant: true` | ✅ Completed 150-step native-loader run (manual) | `examples/configs/recipes/llm/grpo-qwen3-8b-base-dapo-2n8g-long-megatron-qa-mxfp8-nvfp4-mixed.yaml` |
| QA-GRPO real quantization rollout | Grouped-MoE W4A4 | `examples/modelopt/quant_configs/nvfp4_experts.yaml` with `policy.generation.real_quant: true` | ✅ Two-step Qwen3.5 native-loader run | `examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-2n8g-megatron-ep16tp2cp2.yaml` with TP1/CP1/EP16 policy and TP4 rollout overrides |
| QA-GRPO real quantization rollout | W4A16 | `examples/modelopt/quant_configs/nvfp4_a16_mlp_only.yaml` with `policy.generation.real_quant: true` | Historical convergence; native-loader revalidation pending | `examples/configs/recipes/llm/grpo-qwen3-8b-base-dapo-2n8g-long-megatron-qa-nvfp4-w4a16.yaml` |
| QA-GRPO real quantization rollout (SingleController, non-colocated) | W4A16 | `examples/modelopt/quant_configs/nvfp4_a16_mlp_only.yaml` with `policy.generation.real_quant: true` | ✅ 150-step native-loader run, matches legacy `run_grpo.py` (manual); nightly | `examples/configs/recipes/llm/grpo-qwen3-8b-base-dapo-2n8g-long-megatron-qa-nvfp4-w4a16-noncolocated-single-controller.yaml` |
| QA-GRPO real quantization rollout | W4A16 | `examples/modelopt/quant_configs/nvfp4_experts_weightonly.yaml` with `policy.generation.real_quant: true` | Historical hybrid MoE/Mamba convergence; native-loader revalidation pending | `examples/configs/recipes/llm/grpo-nanov3-30ba3b-4n4g-megatron-qa-nvfp4-w4a16-real.yaml` |
| QA-GRPO real quantization rollout | W4A4 | `examples/modelopt/quant_configs/nvfp4_experts.yaml` with `policy.generation.real_quant: true` | Historical 300-step Qwen3-30B-A3B run; native-loader revalidation pending | `examples/configs/recipes/llm/grpo-qwen3-30ba3b-4n4g-megatron-qa-nvfp4-w4a4-real.yaml` |

The `nvfp4_a16.yaml` custom YAML enables NVFP4 e2m1 weight quantization (with dynamic e4m3 micro-block scales) and leaves activations unquantized; weights are still exercised through both Megatron training and vLLM generation. The `nvfp4_a16_mlp_only.yaml` recipe restricts W4A16 to MLP weights for real-quant rollout. The `nvfp4_experts_weightonly.yaml` recipe, used for Nano3 real-quant rollout, applies W4A16 to routed experts only and keeps Mamba, attention and shared experts in BF16.

## Dynamic FP8 KV Cache

For vLLM rollouts with FP8 precision (including MXFP8 weights), configure:

```yaml
policy:
  generation:
    vllm_cfg:
      precision: fp8
      kv_cache_dtype: fp8_per_token_head
    vllm_kwargs:
      attention_backend: TRITON_ATTN
```

K and V scales are computed independently for each token and KV head when writing the cache, and stored alongside the FP8 cache. Static policy KV scales are not synchronized during weight refits. This requires a vLLM build supporting `fp8_per_token_head`. Explicitly incompatible attention backends raise an error; when no backend is specified, vLLM selects or rejects the backend. NeMo RL does not override the configured backend.

DeepSeek's specialized MLA cache and ModelOpt `real_quant` rollout are not supported. Mamba state caches are unaffected. This configures rollout cache storage; it does not change policy training attention.

For command-line overrides, use `policy.generation.vllm_cfg.kv_cache_dtype=fp8_per_token_head` and `++policy.generation.vllm_kwargs.attention_backend=TRITON_ATTN`.
The default `kv_cache_dtype: auto` preserves the existing cache behavior.

## Simulated KV-Cache Quantization

QARL can apply ModelOpt fake quantization to the attention K/V tensors in both the Megatron policy and the vLLM rollout model. Use the same quantization recipe for both workers so calibrated K/V amax values from the policy can be transferred to matching rollout quantizers during refit. The only supported exception is rollout-only FP8 K/V fake quantization with `use_constant_amax: true`; vLLM computes the constant amax locally, so no policy-side K/V quantization or amax transfer is required.

```yaml
policy:
  quant_cfg: /absolute/path/to/examples/modelopt/quant_configs/kv_cache_fp8.yaml

  generation:
    backend: vllm
    quant_cfg: /absolute/path/to/examples/modelopt/quant_configs/kv_cache_fp8.yaml
```

The KV-only examples are:

- `kv_cache_fp8.yaml` (recommended for FP8): FP8 E4M3 K/V fake quantization with constant amax.
- `kv_cache_nvfp4_constant.yaml` (recommended for NVFP4): NVFP4 K/V fake quantization with dynamic per-block scales and a constant global amax of 448, read as FP8 (`fp8_upcast`) as vLLM's FlashInfer TRT-LLM-gen kernels read the NVFP4 cache on Blackwell.
- `kv_cache_nvfp4.yaml`: the same NVFP4 K/V fake quantization with a calibrated global amax.

Use constant amax for both FP8 and NVFP4 KV. It needs no K/V calibration or amax transfer. In Qwen3-8B W4A16 GRPO with a native NVFP4 KV cache, calibrated amax did not lower the rollout/trainer mismatch over 10 steps and slightly widened its tail: 8 tokens differed by more than 15 nats in log-probability, against 2 with constant amax, out of 5–6M tokens per run.

All three recipes also cast the query to FP8 with scale 1 (the same entry as ModelOpt's `q_fp8_cast` unit). In vLLM 0.33, this matches FlashInfer TRT-LLM-gen on Blackwell (SM100) and FlashAttention 3 with an FP8 KV cache on Hopper. With an FP8 KV cache on Hopper, FlashInfer defaults to an FP8 query for native prefill and a model-dtype query (BF16 or FP16) for XQA decode, so one `*q_bmm_quantizer` setting cannot match both phases. Remove that entry if your rollout backend keeps the query in the model dtype throughout. For NVFP4 KV, `fp8_upcast` models the FlashInfer TRT-LLM-gen FP8 read on SM100; the FlashInfer NVFP4 path on Ampere, Hopper and SM120 reads K/V in the model dtype instead.

NVFP4 K/V quantization has shown training-quality degradation in current experiments. It is intended for studying QARL-based recovery of PTQ accuracy and alternative recipes, including mixed formats and quantizing K/V in only selected layers.

These recipes quantize the attention Q, K and V inputs and leave weights and other activations unchanged. To combine attention quantization with other formats, define all required quantizers in a single recipe.

A converted Megatron checkpoint with saved ModelOpt state restores its saved quantizer settings. For fake-quant rollout, use the recipe that created the checkpoint, or convert the policy again before switching to the query cast and NVFP4 read settings above.

This fake-quant path does not enable vLLM's native KV-cache storage: leave `policy.generation.real_quant` unset and keep `kv_cache_dtype: auto`. To store K/V natively with the same recipes, see [Native FP8 and NVFP4 KV Caches](#native-fp8-and-nvfp4-kv-caches).

## ModelOpt Layer Spec Toggle

For QARL configs, try setting `policy.disable_modelopt_layer_spec=true` first.
This keeps ModelOpt quantization enabled while using the standard Megatron layer specs instead of ModelOpt's custom layer specs. This is usually faster and works for most models, but it is not guaranteed for every architecture or recipe. If you encounter errors with the standard Megatron layer specs, leave it unset or set it to `false` to exercise ModelOpt's Megatron layer-spec path.

## Quantization-Aware GRPO (QA-GRPO)

### Configuration

The QA-GRPO config extends the standard Megatron GRPO config by adding quantization parameters. See [Verified Configurations](#verified-configurations) for the status of W4A4 vs W4A16 on GRPO.

```yaml
# examples/modelopt/qa_grpo_llama8b_megatron.v2.yaml
defaults: "../configs/grpo_math_8B_megatron.yaml"

policy:
  quant_cfg: "examples/modelopt/quant_configs/nvfp4_a16.yaml"
  quant_calib_data: "cnn_dailymail"
  quant_calib_size: 512
  quant_batch_size: 1
  quant_sequence_length: 2048

  generation:
    quant_cfg: "examples/modelopt/quant_configs/nvfp4_a16.yaml"
```

### Running QA-GRPO

**Single node (8 GPUs):**

```bash
uv run examples/run_grpo.py \
  --config examples/modelopt/qa_grpo_llama8b_megatron.v2.yaml \
  policy.model_name=meta-llama/Llama-3.1-8B-Instruct
```

**Via Slurm:**

```bash
COMMAND="uv run examples/run_grpo.py \
  --config examples/modelopt/qa_grpo_llama8b_megatron.v2.yaml \
  policy.model_name=meta-llama/Llama-3.1-8B-Instruct \
  checkpointing.checkpoint_dir=results/qa_grpo" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=1 \
    --account=YOUR_ACCOUNT \
    --job-name=qa-grpo \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

## Real-Quant ModelOpt Rollout

Real-quant rollout exercises deployment-style vLLM kernels during RL, not only the fake-quant training path. With `policy.generation.real_quant: true`, the Megatron policy worker exports canonical ModelOpt tensors through Megatron-Bridge, and vLLM loads them through its native ModelOpt checkpoint path. The policy training worker remains a QAT model.

NVFP4 W4A4 and W4A16 are supported recipe examples of this general path; see the validation matrix above for their current status. The policy recipe must select only formats and tensors supported by the target model and pinned vLLM loader; no separate generation-side recipe or ignore list is applied.

`policy.generation.real_quant_ignore` has been removed and is rejected at startup, even when empty or null. Move its exclusions into the ModelOpt recipe selected by `policy.quant_cfg`, so training and real-quant rollout use the same selection. The shipped Nano3, Nemotron3 Super, and Qwen3 MoE real-quant recipes already use `nvfp4_experts_weightonly.yaml` (W4A16) or `nvfp4_experts.yaml` (W4A4). These recipes enable only routed-expert quantizers and explicitly exclude MTP; attention, shared experts, and other non-routed-expert paths remain in their native dtype.

For NVFP4 MoE refit, the resolved vLLM backend must be `VLLM_CUTLASS`, `FLASHINFER_TRTLLM`, `FLASHINFER_CUTLASS`, `FLASHINFER_CUTEDSL_BATCHED`, or `MARLIN`. Other backends are rejected at model load because their CUDA-graph scale storage is not preserved by the refit integration. This restriction also applies when CUDA graphs are disabled.

### Native FP8 and NVFP4 KV Caches

ModelOpt KV quantizers can also select native FP8 or NVFP4 cache storage with `real_quant: true`, either alongside quantized weights or with BF16 weights. Keep `generation.quant_cfg: null`, `generation.vllm_cfg.precision: bfloat16`, and `generation.vllm_cfg.kv_cache_dtype: auto`, and do not set `generation.vllm_kwargs.kv_cache_dtype` (setup rejects any value other than `auto`); the policy-produced `quantization_config` selects the native cache format. The existing dynamic per-token/head FP8 and simulated KV paths above retain their own configuration.

For KV-only quantization, apply the following overrides to `examples/modelopt/qa_grpo_math_megatron.yaml` and keep its `policy.quant_calib_data` and `policy.quant_calib_size`: ModelOpt requires calibration inputs at setup even when the K/V range is fixed. The recommended constant-amax recipes are `kv_cache_fp8.yaml` (FP8) and `kv_cache_nvfp4_constant.yaml` (NVFP4); `kv_cache_nvfp4.yaml` calibrates the NVFP4 global range instead.

```yaml
policy:
  quant_cfg: examples/modelopt/quant_configs/kv_cache_fp8.yaml
  generation:
    backend: vllm
    real_quant: true
    quant_cfg: null
    vllm_cfg:
      precision: bfloat16
      kv_cache_dtype: auto
      load_format: dummy
```

To combine weight and KV quantization, enable the K/V quantizers in the same policy recipe as the weights. For now, every standard attention layer must use the same KV format: enable K/V quantizers with one format on all of them. A recipe that quantizes K/V in only some layers, or uses different KV formats in different layers, is rejected at setup. This is a temporary limit of the current pins, not of the design: ModelOpt's functional export, which refit uses, emits one model-wide KV format, and vLLM's ModelOpt loader does not read per-layer KV formats. vLLM 0.35.0 added the per-layer KV-cache dtype support that per-layer formats need. Use symmetric per-tensor E4M3 for FP8 KV, or block-16 E2M1 with dynamic E4M3 block scales for NVFP4 KV. Query quantization is optional; enabled Q uses per-tensor E4M3. Bridge validates the quantizers' formats, transforms and ownership before export; rotated, affine, asymmetric K/V, custom backends and unsupported layouts are rejected.

`use_constant_amax: true`, as in `kv_cache_fp8.yaml` and `kv_cache_nvfp4_constant.yaml`, uses ModelOpt's fixed range of **448** for both FP8 and NVFP4 KV, without adding `_amax` checkpoint buffers. The exported attention scale is `amax / 448`, so this setting exports scale 1; it does not describe the local E2M1 range. The same option can be applied to K/V quantizers in a custom recipe.

Each complete refit carries Q/K/V scale companions through the existing weight stream. Native vLLM reload updates the persistent attention buffers. Changed scales invalidate cached launch coefficients and recapture CUDA graphs after the KV cache wakes up. Unchanged scales reuse graphs, except with attention/output quantization fusion, whose weight-side scale caches require recapture after each refit.

Native KV caches support standard attention; MLA is unsupported. Learner P (the softmax output) QDQ remains deferred, so this does not establish exact learner/inference attention parity. On Blackwell, vLLM's NVFP4 KV kernels also round the attention output to FP8, which these recipes do not simulate. Combined W4A16 with native FP8 or NVFP4 KV has run in GRPO on vLLM 0.33.0. Combined runs and resume on the pinned vLLM 0.35.0, multi-seed convergence and performance qualification remain pending.

### Minimal Configuration

Start from a Megatron GRPO config, set the ModelOpt weight-only recipe on the policy, and enable real quantization for generation:

```yaml
policy:
  quant_cfg: examples/modelopt/quant_configs/nvfp4_a16_mlp_only.yaml

  generation:
    backend: vllm
    real_quant: true
```

For routed-expert Qwen3 MoE W4A4, use the block-16 E2M1 policy recipe:

```yaml
policy:
  quant_cfg: examples/modelopt/quant_configs/nvfp4_experts.yaml

  generation:
    backend: vllm
    real_quant: true
```

ModelOpt derives the canonical configuration from `policy.quant_cfg`, and vLLM selects the corresponding native method. NeMo RL does not infer W4A4, W4A16, or another format from recipe names, and it does not translate unsupported schemas. Depending on vLLM, an unsupported format or fused-layer combination may be rejected or may select an unquantized fallback. Inspect representative native methods before treating a recipe as qualified.

For the pinned vLLM 0.35.0 loader, see the [ModelOpt schema support table](/design-docs/modelopt-real-quant-architecture#formats). `FP8_PER_CHANNEL_PER_TOKEN` and `FP8_PB_WO` cover dense linear layers only in uniform schemas; inside mixed schemas, `FP8_PB_WO` also covers MoE when all block-FP8 MoE layers share one group size. ModelOpt can export MXFP4 beyond GPT-OSS; the limitation is consuming that schema through this real-quant rollout/refit path, not ModelOpt export itself. vLLM's separate GPT-OSS MXFP4 weight-only loader is not interchangeable with this path. Loader support is source-checked; only the validation matrix above describes empirically validated workflows.

For Nano3 W4A16 real-quant rollout, use the routed-expert weight-only policy recipe. It quantizes only routed experts and leaves Mamba, attention and shared experts in BF16:

```yaml
policy:
  quant_cfg: examples/modelopt/quant_configs/nvfp4_experts_weightonly.yaml

  generation:
    backend: vllm
    real_quant: true
    vllm_cfg:
      gpu_memory_utilization: 0.35
      enable_prefix_caching: false
```

The ready-to-run 2-node DAPO long-context recipe is:

```text
examples/configs/recipes/llm/grpo-qwen3-8b-base-dapo-2n8g-long-megatron-qa-nvfp4-w4a16.yaml
```

The ready-to-run Nano3 4-node x 4-GPU smoke recipe is:

```text
examples/configs/recipes/llm/grpo-nanov3-30ba3b-4n4g-megatron-qa-nvfp4-w4a16-real.yaml
```

The Qwen3-30B-A3B W4A4 real-quant recipe is:

```text
examples/configs/recipes/llm/grpo-qwen3-30ba3b-4n4g-megatron-qa-nvfp4-w4a4-real.yaml
```

This recipe contains the 300-step, 256-example-validation campaign settings.
The GB200 nightly driver overrides it to a two-step, 32-example smoke test.

For a BF16 baseline, copy the recipe, remove `policy.quant_cfg`, `policy.generation.quant_cfg`, and `policy.generation.real_quant`, and use distinct checkpoint and log directories.

### Running the Example

From the repository root inside the NeMo RL container:

```bash
uv run --extra mcore --extra modelopt --extra vllm \
  examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen3-8b-base-dapo-2n8g-long-megatron-qa-nvfp4-w4a16.yaml
```

For Nano3:

```bash
uv run --extra mcore --extra modelopt --extra vllm \
  examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-nanov3-30ba3b-4n4g-megatron-qa-nvfp4-w4a16-real.yaml
```

For Qwen3 MoE W4A4:

```bash
uv run --extra mcore --extra modelopt --extra vllm \
  examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen3-30ba3b-4n4g-megatron-qa-nvfp4-w4a4-real.yaml
```

For Slurm, wrap the same command in `ray.sub` as shown in [Running QA-GRPO](#running-qa-grpo). Keep each quantized and BF16 comparison arm separate and use distinct checkpoint directories.

### Checkpoints and Fresh Starts

For a clean first-step comparison, use a new, empty `checkpointing.checkpoint_dir`; NeMo RL resumes automatically from the highest `step_*` directory it finds. The Megatron policy path also uses a converted startup checkpoint, so move aside both the training checkpoint and the converted Megatron checkpoint before launching:

```bash
# Training checkpoint: matches `checkpointing.checkpoint_dir` in your config.
mv checkpoints/grpo-qwen3-8b-base-dapo-2n-long-w4a16 checkpoints/grpo-qwen3-8b-base-dapo-2n-long-w4a16.old

# Converted Megatron checkpoint: under `$NRL_MEGATRON_CHECKPOINT_DIR` if set,
# else `$HF_HOME/nemo_rl` or `~/.cache/huggingface/nemo_rl`. The subdirectory is
# named after the HF model and the Megatron-Bridge version (`<model>__mbridge_<version>`);
# see "Megatron Checkpoint Directory" below.
MEGATRON_CKPT_ROOT="${NRL_MEGATRON_CHECKPOINT_DIR:-${HF_HOME:-$HOME/.cache/huggingface}/nemo_rl}"
mv "$MEGATRON_CKPT_ROOT/<hf-model-subdir>" "$MEGATRON_CKPT_ROOT/<hf-model-subdir>.old"
```

If `NRL_MEGATRON_CHECKPOINT_DIR` is set, move aside the subdirectory used by the run. On first startup, the log should show that iteration 0 was saved or loaded from a freshly generated conversion checkpoint.

For long runs on queues with short wall times, enable periodic checkpointing and submit dependency jobs with `afterany` so the next job can resume from the checkpoint written by the previous job.

### Log Checks

A healthy W4A16 real-rollout run should include these lines or equivalent vLLM logs:

```text
quantization=modelopt_fp4
Weight-only FP4 compression will be used leveraging the Marlin kernel
MegatronQuantPolicyWorker[rank=0]: Packed ... groups of tensors
```

A W4A4 run should show the same ModelOpt checkpoint/refit signals and an activation-quantizing native method. Backend selection and validation are owned by vLLM rather than a NeMo RL format-specific check.

It should not include:

```text
Using rollout logprobs
negative scales
CUDA error: invalid argument
```

For an initial sanity check, compare the first `Generation KL Error` with the BF16 baseline. They should be close on step 1. A substantially larger W4A16 first-step KL usually means the rollout model does not match the policy model, the run reused a stale checkpoint, or the real-quant export/refit path did not load the expected tensors.

### Troubleshooting

| Symptom | Likely Cause | Action |
|---|---|---|
| vLLM does not log `quantization=modelopt` | `policy.generation.real_quant` is not set or generation is not using vLLM | Check the YAML under `policy.generation` |
| `Using rollout logprobs` appears | The run is bypassing policy/reference logprob computation | Do not use rollout logprobs for real-quant validation |
| First-step W4A16 `Generation KL Error` is much higher than BF16 | Stale resume state, a stale converted Megatron checkpoint on the Megatron path, or a refit/export mismatch | Use a fresh training checkpoint directory; on Megatron also move aside the converted startup checkpoint; confirm packed tensors are streamed |
| `negative scales` warning appears | Invalid or stale NVFP4 scale tensors reached vLLM | Use a fresh checkpoint directory and verify `policy.quant_cfg` resolves to a supported NVFP4 recipe |
| Nano3 first-step KL is high while dense W4A16 is healthy | The policy recipe quantized a Nano3-sensitive path or the exported payload does not match the native vLLM layout | Use `nvfp4_experts_weightonly.yaml` as `policy.quant_cfg` and inspect the first refit |
| CUDA invalid argument during refit or generation | vLLM consumed malformed packed tensors or stale IPC state | Restart from a fresh job and inspect the first real-quant refit logs |

## Quantization-Aware Distillation (On-Policy QAD)

QAD combines on-policy distillation with quantization. The student model is quantized while the teacher remains in full precision, allowing the student to recover accuracy lost from quantization through knowledge distillation.

### Configuration

```yaml
# examples/modelopt/qa_distillation_math_megatron.yaml
defaults: "../configs/distillation_math_megatron.yaml"

policy:
    quant_cfg: "NVFP4_DEFAULT_CFG"
    quant_calib_data: "cnn_dailymail"
    quant_calib_size: 512
    quant_batch_size: 1
    quant_sequence_length: 2048

    generation:
        quant_cfg: "NVFP4_DEFAULT_CFG"
```

### Running QAD

```bash
uv run examples/run_distillation.py \
  --config examples/modelopt/qa_distillation_math_megatron.yaml \
  policy.model_name=Qwen/Qwen3-1.7B \
  teacher.model_name=Qwen/Qwen3-1.7B
```

## Quantization Parameters

These parameters are added under the `policy` section:

| Parameter | Description |
|---|---|
| `quant_cfg` | Quantization config. Accepts: a built-in ModelOpt config name (e.g. `"NVFP4_DEFAULT_CFG"`), a built-in ModelOpt PTQ recipe name (e.g. `"general/ptq/nvfp4_default-fp8_kv"`, suffix optional), or the path to a custom YAML recipe (e.g. `"examples/modelopt/quant_configs/nvfp4_a16.yaml"`). Use absolute paths for user-authored recipes in Ray/container workers. See `examples/modelopt/quant_configs/` for an example and `modelopt_recipes/general/ptq/` in Model-Optimizer for the canonical YAML format. |
| `quant_calib_data` | Dataset name used for calibration. See the [ModelOpt PTQ examples](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/llm_ptq) for supported datasets. |
| `quant_calib_size` | Number of samples for the calibration pass |
| `quant_batch_size` | Batch size during calibration |
| `quant_sequence_length` | Sequence length for calibration data |

For fake-quant rollout, `policy.generation.quant_cfg` should match `policy.quant_cfg`. For real-quant rollout, leave `policy.generation.quant_cfg` unset or `null`; the canonical vLLM configuration is generated exclusively from `policy.quant_cfg` after policy initialization.

Generation-specific parameters are added under `policy.generation`:

| Parameter | Description |
|---|---|
| `quant_cfg` | ModelOpt recipe used only for simulated/fake-quant vLLM generation. Set it to `null` for real-quant rollout. |
| `real_quant` | When `true`, vLLM receives ModelOpt-packed weights and deployment scales during refit. `policy.quant_cfg` selects the format. Verify that the pinned vLLM selects the intended native method; unsupported schemas may be rejected or may fall back to an unquantized method. When unset or `false`, vLLM uses fake-quantized generation. |
| `real_quant_export_cpu_offload` | Boolean required for real-quant rollout. Defaults to `false`: colocated CUDA-IPC and non-colocated collective refit consume the packed export tensors on GPU, and holding them there costs at most the largest exported parameter (for example the vocabulary matrix) for one group. Set to `true` to copy the packed export tensors to CPU before refit: this lowers that transient GPU memory, and the GPU -> CPU -> GPU round trip slows every refit (for example 33.3 s instead of 21.9 s per refit for Qwen3-30B-A3B NVFP4 W4A4 on 16 GPUs). |

## Megatron Checkpoint Directory

On first run, the HF model is automatically converted to a Megatron checkpoint. By default, this checkpoint is saved under `$HF_HOME/nemo_rl` (or `~/.cache/huggingface/nemo_rl` if `HF_HOME` is not set). To control where the converted checkpoint is stored — for example, to keep it alongside your experiment outputs — set the `NRL_MEGATRON_CHECKPOINT_DIR` environment variable:

```bash
export NRL_MEGATRON_CHECKPOINT_DIR="/path/to/your/megatron/checkpoints"
```

## Transformer Engine Training vs. ModelOpt QARL

Low-precision training and deployment-matched QARL serve different purposes:

- **Transformer Engine (TE) FP8/FP4 training** uses native low-precision kernels and adaptive scales to reduce training cost while aiming for BF16-like learning. Enabling low-precision compute during RL is not, by itself, QARL: it does not ensure that training matches the final quantized inference recipe. See [FP8 training](/development/fp8) and the [TE training flow](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html).

- **ModelOpt QARL** trains the policy for its intended deployment quantization, including mixed formats across layers and calibrated scales where required. Simulated QAT uses QDQ in the forward pass and higher-precision backpropagation with STE; rollout can use fake quantization or native real-quant kernels. Export preserves the supported deployment recipe. See [ModelOpt QAT](https://nvidia.github.io/Model-Optimizer/guides/_basic_quantization.html#quantization-aware-training-qat-and-quantization-aware-distillation-qad).

For calibrated ModelOpt NVFP4 QARL, "static" refers to the global scale: it is calibrated before QAT and held fixed, while block scales can still be computed dynamically. TE instead adapts its training scales to changing tensors for training efficiency; those scales are not calibrated for a fixed deployment recipe.

## Supported Quantization Formats

- **Weight quantization**: per-tensor, per-channel, and block-wise formats are supported by fake-quant rollout. Real-quant rollout accepts only formats supported by both ModelOpt functional export and the pinned vLLM. Static NVFP4 preserves calibrated per-block and global amax state through distributed reconstruction.
- **Input (activation) quantization**: fake-quant rollout supports the existing ModelOpt recipes. Real-quant activation support is limited to canonical ModelOpt formats accepted by the pinned vLLM; required activation sidecars are emitted by ModelOpt and transported without format-specific NeMo RL handling.

## Exporting Megatron Checkpoints

After quantization-aware training, a Megatron checkpoint contains BF16 weights alongside quantization metadata (amax values, scales). To export it to a fully quantized HuggingFace format (with real low-precision weights), use the Megatron-Bridge export tool. The exported checkpoint is ready for deployment with inference engines like vLLM or TensorRT-LLM.

From within the NeMo RL container:

```bash
cd /opt/nemo-rl

PYTHONPATH=$PWD/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM:${PYTHONPATH:-} \
uv run --extra mcore --extra modelopt \
  torchrun --nproc_per_node <pipeline-parallel-size> \
  examples/modelopt/export_quantized_to_hf.py \
  --hf-model-id <hf-model-name-or-path> \
  --megatron-load-path <path-to-megatron-checkpoint>/policy/weights \
  --export-dir <output-hf-directory> \
  --tp 1 --pp <pipeline-parallel-size>
```

- `examples/modelopt/export_quantized_to_hf.py` is a thin wrapper around `Megatron-Bridge/examples/quantization/export.py`. All CLI flags pass through to the upstream script unchanged.
- `--hf-model-id` should point to the original (pre-training) HuggingFace model so that the exporter knows the model architecture and tokenizer.
- The `PYTHONPATH` prefix exposes Megatron-LM's `megatron.training` to the bridge script.
- **`--tp 1` is required**: modelopt currently does not support TP>1 at export time. Training at TP>1 is fine; the bridge re-shards on load via `mp_overrides`.
- **`--pp` can be >1** for large models that don't fit on one GPU. `--nproc_per_node` must equal `--pp` (since `--tp` is fixed at 1).

## Limitations

- **Generation**: Currently only vLLM is supported for generation.
- **Automodel backend**: Quantization support for the Automodel policy worker is not yet implemented.
- **Real-quant rollout**: The native-loader path has end-to-end functional coverage for dense W4A16 and two-step grouped-MoE W4A4 coverage. Other W4A4, MoE, and hybrid MoE/Mamba recipes still require architecture-specific validation. The policy recipe must leave unsupported or sensitive paths in BF16.
- **Real-quant refit transport**: NIXL, custom checkpoint engines, `nccl_reshard`, and remote sparse-delta transports are not supported because they bypass vLLM's native layerwise reload lifecycle.
- **Fake-quant refit transport**: `nccl_reshard` is not supported because its bulk weight path skips ModelOpt weight folding and amax export.
- **SingleController refit watchdog**: a failed native layerwise reload leaves the vLLM worker unusable, so a real-quant refit aborted by `async_rl.generation_fleet_health.refit_timeout_s` cannot be retried. Set the timeout above the measured real-quant refit time, or to `null`.
- **Router Replay (R3)**: R3 is supported on the Megatron policy path.
- **Real-quant activation formats**: Runtime support is the intersection of formats emitted by ModelOpt and complete fused-layer combinations accepted by the pinned vLLM. The architecture supports mixed formats without downstream format branches, but only entries in the validation table above should be treated as empirically validated.
- **Pinned vLLM format limits**: The [vLLM 0.35.0 ModelOpt schema support table](/design-docs/modelopt-real-quant-architecture#formats) distinguishes uniform and mixed schemas, including dense-versus-MoE limits. MXFP4 export support and vLLM's separate GPT-OSS loader do not imply support through this ModelOpt rollout/refit path.
- **Model support**: Dense Transformer, MoE (Mixture of Experts), and hybrid MoE/Mamba models are supported on the Megatron policy + vLLM generation path when Megatron-Bridge and ModelOpt support the model architecture and quantization recipe.
