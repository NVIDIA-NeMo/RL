---
title: "End-to-End W4A4 NVFP4 with Per-Token Rollout"
---
## Overview

NeMo RL provides an end-to-end W4A4 NVFP4 path in which selected routed-expert MLP computations use per-token activation scaling during both policy training and vLLM rollout on NVIDIA Blackwell GPUs. Transformer Engine (TE) performs the training computation, and vLLM uses NVFP4 fused-MoE rollout kernels with the same activation-scaling granularity.

The feature is designed around a reusable training-to-rollout contract: policy workers retain BF16 source weights, refit transports BF16, and rollout workers own quantization into their serving representation. Eligibility is determined from the constructed vLLM model's routed-expert capabilities rather than an architecture-name allowlist. See [Validated Configuration](#validated-configuration) and [Current Limitations](#current-limitations) for the tested release boundary.

The model keeps BF16 master parameters and FP32 optimizer states. Attention, routers, shared experts, embeddings, normalization layers, and selected boundary layers remain in BF16. The policy backward pass currently uses TE's dequantized path.

After every policy update, NeMo RL exports the updated BF16 weights to each vLLM engine, colocated or not. The rollout workers quantize routed-expert weights while vLLM's native `reload_weights` API consumes the checkpoint-format stream before the next rollout. Training remains unaware of the rollout representation.

The [experimental SGLang path](#experimental-sglang-rollout) shares the training settings and BF16 refit contract. The validation and performance results on this page cover vLLM.

## How It Works

```mermaid
flowchart LR
    A[TE per-token NVFP4 policy training] --> B[Megatron-Bridge HF weight export]
    B --> C[BF16 refit stream]
    C --> D[vLLM native reload_weights]
    D --> E[Quantize routed experts at load time]
    E --> F[Restore kernel-format storage]
    F --> G[vLLM per-token NVFP4 rollout]
    G --> A
```

### Per-token NVFP4 policy training

`policy.megatron_cfg.fp4_cfg` enables TE NVFP4, while `te_precision_config_file` selects which modules use it. The provided precision recipe applies NVFP4 only to routed-expert MLP linears and keeps attention, dense MLPs, and shared experts in BF16.

`fp4_param` defaults to `false`, which keeps persistent model parameters in BF16. NVFP4 is used for the selected forward computations, while the optimizer continues to update the BF16 model through FP32 master parameters. FP8 and FP4 cannot be enabled together.

During policy training, per-token activation scaling gives each token its own activation range. This reduces the effect of outlier tokens and matches the activation granularity used by the rollout kernel.

### Weight refit

Megatron-Bridge exports the updated policy weights with Hugging Face parameter names and reconstructs tensors across the training TP, PP, and EP topology, sending plain BF16. This is the same transport representation used by a BF16-only run.

Each vLLM engine receives the BF16 stream, over CUDA IPC when colocated and as NCCL broadcasts otherwise, and feeds it to vLLM's native `reload_weights` API. Routed-expert projections are quantized at load time, mirroring the fp8/mxfp8 real-quant rollout path. The projections are identified from the destination `RoutedExperts` container's vLLM checkpoint mapping, not from model-family names. For gated experts, W1 and W3 (often gate and up) share one per-expert global scale, while W2 (often down) is quantized independently. For non-gated experts, vLLM's `moe_config.is_act_and_mul` is false and the checkpoint mapping contains only W1 (up) and W2 (down); both are quantized independently. BF16 boundary layers pass through unchanged.

If quantization or load fails, the engine still drains the rest of the stream so the policy workers are not left blocked, then raises instead of serving stale weights.

### Per-token vLLM rollout

NeMo RL configures vLLM with the `nvfp4_pertoken` quantization mode. During refit, vLLM loads the packed expert weights, prepares them for the FlashInfer fused-MoE runtime, and rebuilds the affected kernels. Rollout activations are quantized dynamically for each token; no static activation calibration is required.

The native reload path restores checkpoint-shaped parameters layer by layer, loads and processes them, then copies the resulting kernel-format tensors back into the storage used by CUDA graphs. A failed or incomplete refit stops the rollout instead of continuing with stale weights.

## Configuration

The complete validated Qwen3-30B-A3B configuration is:

```bash
uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken.yaml
```

The feature-specific policy configuration is:

```yaml
policy:
  generation:
    colocated:
      enabled: true
    nvfp4_pertoken_rollout:
      enabled: true
    vllm_cfg:
      precision: bfloat16
      kv_cache_dtype: auto
      expert_parallel_size: 1

  megatron_cfg:
    moe_router_dtype: fp32
    fp4_cfg:
      enabled: true
      fp4: e2m1
    first_last_layers_bf16: true
    num_layers_at_start_in_bf16: 2
    num_layers_at_end_in_bf16: 4
    te_precision_config_file: examples/te_precision/attn_bf16_mlp_nvfp4.yaml
    env_vars:
      NVTE_NVFP4_ROW_SCALED_ACTIVATION: "1"
      NVTE_NVFP4_DISABLE_RHT: "1"
      NVTE_NVFP4_DISABLE_2D_QUANTIZATION: "1"
      NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING: "1"
      NVTE_BACKWARD_OVERRIDE: dequantized
```

The rollout BF16 exclusions are derived from the effective `first_last_layers_bf16`, `num_layers_at_start_in_bf16`, and `num_layers_at_end_in_bf16` settings, so recipes do not duplicate layer paths.
For migration, an explicit `additional_ignore` is accepted only when it uses complete `*.layers.<index>.mlp.experts*` patterns and exactly matches that derived boundary. At method selection, these patterns encode decoder-layer indices rather than literal module paths, so `mixer.experts` and `mlp.experts` honor the same training precision boundary.

### SingleController

The SingleController path uses the same training and rollout settings with non-colocated vLLM rollout:

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken-single-controller.yaml
```

The recipe trains on 4 nodes and serves rollouts from the other 4. Validation is not available on SingleController yet, so the recipe turns it off.
The recipe is on-policy (`in_order`, zero lookahead). `in_order` with lookahead 1 and `windowed` with staleness 1 were also run; `ready_first` and `weight_fifo` were not. In-flight rollouts pause across each quantized refit.
Checkpoint save and resume have not been run on SingleController (the test scripts turn checkpointing off), and neither has vLLM TP>1.

### Experimental SGLang rollout

SingleController can use SGLang on separate rollout GPUs. This path still needs end-to-end Blackwell validation. Use the same BF16 policy, TE recipe, Megatron boundaries and `policy.generation.nvfp4_pertoken_rollout` block as for vLLM. Keep `refit_transport: null` and `sglang_cfg.quantization.scheme: bf16`. The latter describes the tensors on the wire. Start from a BF16 gated MoE checkpoint with separate gate, up and down projections. Set `tp_size`, `pp_size`, `ep_size`, `dp_size` and `sglang_server_config.num_gpus_per_engine` explicitly to 1. TP1 is required because the pinned engine reports only rank zero's refit result. A failure on another rank could leave stale weights in service. Both the hidden size and expert intermediate size must be divisible by 128. Leave at least one routed layer outside the BF16 boundaries. Legacy GRPO and colocated SGLang refit are unsupported.

The [pinned SGLang engine](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/quantization/nvfp4_online.py#L68-L102) sets `use_per_token_activation=True` internally for `--quantization nvfp4_online`. FlashInfer computes the activation scales per token on SM100/SM103. No calibration artifact or extra activation flag is needed.

- With no BF16 boundaries, the default runner is `--moe-runner-backend flashinfer_trtllm`.
- With BF16 boundaries, leave `moe_runner_backend` unset or use `flashinfer_trtllm_routed`. Both runners pack BF16 expert weights into a block layout. Only the [routed variant restores the checkpoint shape](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/quantization/unquant.py#L443-L483) on this pin. Using the plain runner for mixed precision would require extending that SGLang restore hook to both variants. The [routed FP4 kernel receives the per-token scales](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py#L1044-L1064).
- The driver translates the normalized layer patterns into comma-separated dotted names in each engine's `SGLANG_FP4_IGNORED_LAYERS`. The [matcher](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/quantization/utils.py#L48-L59) respects path components, so `layers.1` leaves `layers.10` eligible. SGLang merges these with any checkpoint exclusions. Avoid checkpoints with extra exclusions.

#### Refit and CUDA graphs

SingleController pauses generation, invalidates KV state, opens one `begin_weight_update` session and broadcasts HF-named BF16 buckets over SGLang's NCCL group. Both [`update_weights_from_distributed` and default `update_weights_from_tensor`](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/model_executor/model_runner_components/weight_updater.py#L252-L305) call the model loader. Direct tensor loading bypasses it. The [online loader](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/quantization/nvfp4_online.py#L350-L474) pairs W1 and W3 across buckets for a shared expert scale, handles W2 independently and writes packed weights, block scales and per-tensor scales.

After every rank finishes, one `end_weight_update` [recomputes the alphas](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/quantization/modelopt_quant.py#L2207-L2236) and [prepares kernel layouts and `g1_scale_c`](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py#L579-L596). A bucket update alone leaves these derived tensors stale. Finalizing each bucket would shuffle previously packed weights again. [In-place copies](https://github.com/sgl-project/sglang/blob/3003d70f680d41c59d1b7acbf65cb47795dfd19e/python/sglang/srt/layers/utils/common.py#L58-L71) preserve graph addresses only for unchanged shapes and dtypes.

Use complete, fixed-layout refits. The pin retains unmatched gate/up shards without checking for missing projections at session end. Supporting partial streams would require SGLang to track expert coverage per session and reject or clear incomplete pairs before finalization. Restart the job on a refit error. NeMo RL leaves failed online updates paused to prevent serving mixed versions.

#### GB200 validation

Use eight nodes with four Blackwell GPUs each and the locked SGLang environment. Four nodes train and four serve 16 TP1 engines. Save this overlay as `.cache/sglang-nvfp4.yaml` from the repository root. It inherits the Qwen3-30B-A3B recipe's TE settings, two leading and four trailing BF16 layers, and zero lookahead.

```yaml
defaults: ../examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken-single-controller.yaml
async_rl:
  generation_fleet_health:
    refit_timeout_s: null
policy:
  router_replay:
    enabled: false
  generation:
    backend: sglang
    sglang_cfg:
      quantization:
        scheme: bf16
      dtype: bfloat16
      context_length: ${policy.max_total_sequence_length}
      tp_size: 1
      dp_size: 1
      pp_size: 1
      ep_size: 1
      random_seed: 42
      mem_fraction_static: 0.6
      skip_server_warmup: true
      cuda_graph_backend_prefill: disabled
      disable_cuda_graph: false
      sglang_server_config:
        needs_offload: false
        cpu_weight_backup: false
        sglang_server_concurrency: 1024
        pause_generation_mode: retract
        num_gpus: 16
        num_gpus_per_engine: 1
      sglang_router_config:
        use_external_router: false
        retry_max_retries: 5
        cb_failure_threshold: 10
      sglang_fault_tolerance_config:
        use_fault_tolerance: false
grpo:
  max_num_steps: 4
checkpointing:
  enabled: false
logger:
  wandb_enabled: false
  log_dir: logs/sglang-nvfp4-smoke
```

Run each command on a fresh fleet. The BF16 control uses Triton to preserve expert weight shapes across refits on GB200. The next two runs exercise online NVFP4 with eager execution and decode graphs. The fourth removes the BF16 boundaries to exercise the plain FlashInfer runner.

```bash
cfg=.cache/sglang-nvfp4.yaml
uv run examples/run_single_controller.py --config "$cfg" \
  policy.generation.nvfp4_pertoken_rollout.enabled=false \
  +policy.generation.sglang_cfg.moe_runner_backend=triton logger.log_dir=logs/sglang-bf16
uv run examples/run_single_controller.py --config "$cfg" \
  policy.generation.sglang_cfg.disable_cuda_graph=true logger.log_dir=logs/sglang-nvfp4-eager
uv run examples/run_single_controller.py --config "$cfg" logger.log_dir=logs/sglang-nvfp4-graphs
uv run examples/run_single_controller.py --config "$cfg" \
  policy.megatron_cfg.first_last_layers_bf16=false logger.log_dir=logs/sglang-nvfp4-all
```

1. For the two mixed-precision runs, confirm layers 0, 1 and 44–47 remain BF16 on both sides and all 42 interior expert layers use the online FP4 method. In the fourth run, check all 48 expert layers. Inspect the initial refit and at least two subsequent policy versions. Verify one begin/end pair per version across multiple BF16 buckets and no generation before finalization.
2. On a debug engine, record tensor shapes, dtypes, `data_ptr()` and values after graph capture and after each finalization. Include `w13_weight`, `w2_weight`, their `_scale` and `_scale_2` tensors, `g1_alphas`, `g1_alphas_up`, `g2_alphas` and `g1_scale_c`. Replay a fixed BF16 export with one expert's gate/up and down maxima doubled, splitting gate and up across buckets. Check the expected scale changes against a fresh load of that export. Require stable graph addresses, restored BF16 boundaries and unchanged unrelated experts.
3. After each refit, compare greedy decode and token log probabilities against eager execution with identical weights and fixed prompts. After at least three refits, start an independent NVFP4 engine directly from the same BF16 export with the same boundaries. Score the same token IDs on that fresh engine and on the refitted engine with graph replay. Compare their token log probabilities and confirm replay in a CUDA trace. Check all four training steps for finite losses and log probabilities, valid samples and no stale-cache responses.

<span id="nemotron-3-5-lightning"></span>

## Nemotron 3.5 Lightning

Lightning (30B-A3B) has non-gated ReLU² routed experts. Only the routed experts are quantized; Mamba, attention and shared experts stay BF16. Two recipes use 8 nodes × 4 GPUs (TP=2, EP=8): `grpo-nemotron35-lightning-30ba3b-8n4g-megatron-te-nvfp4-pertoken.yaml` and a 20-step `-quick` variant for nightly coverage. Both set `vllm_kwargs.async_scheduling: false`. At this head only the 20-step `-quick` recipe and the two-step manual check of the full recipe have been run on vLLM 0.33; the full recipe has no convergence run yet, and the 250-step comparison in #4785 used a 48K response budget, CP=2 with sequence packing, and no BF16 boundary layers.

## Validated Configuration

The shipped recipe captures the training and rollout settings used for the end-to-end validation:

| Area | Validated setting |
|---|---|
| Model | Qwen3-30B-A3B-Base (`Qwen3MoeForCausalLM`) |
| Model layout | A routed-expert MoE block in every decoder layer |
| Hardware | 8 nodes with 4 NVIDIA GB200 GPUs per node |
| Algorithm and data | GRPO with DAPOMath17K training and DAPOMathAIME2024 validation |
| Sequence lengths | 2,048-token prompt and up to 20,480-token response |
| Global batch | 32 prompts with 16 generations each, for 512 sequences per step |
| Training parallelism | Megatron TP=2, EP=8, PP=1 |
| Rollout parallelism | Colocated vLLM TP=1, EP=1, PP=1 |
| Policy state | BF16 parameters, FP32 optimizer states, `fp4_param=false` |
| Router replay | `policy.router_replay.enabled=true`. Both measured runs and the shipped recipes enable it: keeping the training and rollout routers in agreement lets NVFP4 training stay stable for longer |
| Refit | BF16 CUDA IPC stream into native vLLM `reload_weights` |

The validation recipe is `grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken.yaml`, a long-running configuration with periodic synchronous checkpoints. Short smoke coverage remains available in `grpo-qwen3-30ba3b-4n4g-megatron-te-nvfp4-pertoken-quick.yaml`.

## Current Limitations

The following limits apply to vLLM. See [experimental SGLang rollout](#experimental-sglang-rollout) for its placement, model and refit requirements.

| Area | Current limitation |
|---|---|
| Model layout | Requires a vLLM `RoutedExperts` container with an unambiguous W1/W2/W3 (gated) or W1/W2 (non-gated) checkpoint mapping; dense-only models are rejected |
| Quantized modules | Routed-expert MLP projections only; dense MLPs, attention, routers, and shared experts remain BF16 |
| Shared-expert fusion | A layout that fuses shared experts into the selected `RoutedExperts` container is rejected |
| Hardware and kernel | NVIDIA Blackwell with the FlashInfer TRT-LLM NVFP4 fused-MoE backend; GB200 is validated |
| Training precision | BF16 persistent parameters with `fp4_param=false`; backward computation uses TE's dequantized path |
| Rollout placement | Colocated or non-colocated vLLM rollout. SingleController requires non-colocated; standalone evaluation is not supported because the dummy-loaded engine requires a refit first |
| vLLM parallelism | EP and PP must be 1; PP>1 is rejected for both engine modes because refit does not yet handle another stage's expert weights. TP remains configurable; the shipped end-to-end recipe uses TP=1 |
| Cache and decoding | `kv_cache_dtype=auto`; speculative decoding is not supported |
| Refit transport | Default transport only (`refit_transport: null`): CUDA IPC/ZMQ when colocated, NCCL collective otherwise |
| Configuration | `generation.quant_cfg`, `generation.real_quant`, and explicit vLLM quantization/load-format overrides are mutually exclusive with this mode |
| Layer exclusions | Derived from the Megatron BF16 boundary; legacy `additional_ignore` must describe exactly the same complete expert layers |
| Algorithm coverage | End-to-end validation is GRPO only, on both `examples/run_grpo.py` and SingleController (see [SingleController](#singlecontroller)). PPO and distillation reuse the same Megatron training worker and vLLM refit path and are expected to work, but are unvalidated and warn at setup, on SingleController too |

An additional architecture is eligible only when Megatron-Bridge can export its HF-named BF16 weights and the pinned vLLM model exposes a complete compatible `RoutedExperts` mapping. Constructed-model inventory and complete-refit checks fail closed on unsupported method assignment, fused shared experts, incomplete or duplicate projections, and incompatible block-16 tensor shapes. A new model should still receive an end-to-end smoke before being listed as validated.

## Performance and GPU Memory

The following comparison uses Qwen3-30B-A3B-Base with DAPO on 8 nodes with 4 GB200 GPUs per node, a global batch size of 512, and a 20K response limit.
Training uses TP=2, EP=8, and PP=1; each vLLM engine uses TP=1. Both runs enable router replay and are configured identically apart from rollout precision. All values are medians over the 900 logged steps shared by the two runs.

| Metric | BF16 | NVFP4 W4A4 | Change |
|---|---:|---:|---:|
| Rollout generation throughput | 472.9 tokens/s/GPU | 661.4 tokens/s/GPU | 1.40x |
| Generation time | 220.5 s | 154.6 s | 1.43x faster |
| Observed step time | 276.4 s | 237.2 s | 14.2% lower |
| Token-normalized end-to-end throughput | 367.1 tokens/s/GPU | 421.1 tokens/s/GPU | 1.15x |
| Policy training throughput | 3,196 tokens/s/GPU | 2,681 tokens/s/GPU | 0.84x |
| Weight transfer and update | 1.8 s | 19.2 s | 17.4 s higher |
| Median response length | 5,608 tokens | 5,612 tokens | 1.00x |

Response length is matched between the two runs, so observed step time is directly comparable and generation throughput is not inflated by longer sequences. The gain comes entirely from W4A4 rollout. Two costs offset it: policy training is slower because the backward path remains dequantized, and refit is substantially slower than a BF16 weight transfer.

All three parts still have headroom. Refit is the largest and is profiled below.
Policy training will improve once the backward path runs natively in NVFP4. The rollout numbers themselves were measured with conservative quantization-kernel settings, so generation has room to improve as well. The end-to-end figure therefore understates what this path can reach; see the roadmap.

NVFP4 stores each quantized weight using an E2M1 value, one E4M3 scale per 16-value block, and one FP32 global scale per tensor. Excluding the small per-tensor scale overhead, this is approximately 4.5 bits per quantized weight, compared with 16 bits for BF16.

Both runs set `gpu_memory_utilization=0.5`. The vLLM logs report the following rollout memory values for each TP=1 engine:

| Rollout memory | BF16 | NVFP4 W4A4 | Change |
|---|---:|---:|---:|
| Model weights | 56.88 GiB | 18.07 GiB | 68.2% lower |
| Available KV cache | 30.37 GiB | 79.70 GiB | 2.62x |
| KV cache token capacity | 331,744 | 870,560 | 2.62x |

These values describe the vLLM rollout model and KV cache, not the peak memory of the complete colocated RL process. Process-wide GPU samples also include TE training workspaces, quantization buffers, and allocator caching, and did not show a lower end-to-end peak in this comparison. The current result therefore demonstrates lower rollout weight memory and greater KV-cache headroom, rather than lower peak memory for the full training process.

Profiling the vLLM-side path showed that native weight loading, rather than IPC transfer or NVFP4 arithmetic, dominates refit time:

| Refit phase | Representative time | Approximate share |
|---|---:|---:|
| vLLM load and layer processing | 13.13 s | 75% |
| NVFP4 quantization | 3.80 s | 22% |
| IPC wait and other work | 0.66 s | 4% |
| Finalization after all layers load | approximately 0 s | approximately 0% |

The load phase is Python-call-bound. Qwen3-30B-A3B emits 64,512 per-expert checkpoint names per refit across 42 quantized layers and 128 experts, and each name passes through vLLM's mapping, loader, and layerwise-reload bookkeeping.

A research-only prototype coalesced those outputs into eight full fused-expert parameters per layer. In paired 90-step runs, the final per-expert path measured 18.42 seconds mean and median refit time; the prototype measured 6.31 seconds mean and 6.38 seconds median, a 2.92x improvement. Both runs completed successfully. The prototype is not part of this feature because complete fused-parameter loading depends on vLLM's internal expert layout and should be implemented upstream. The proposal and reproducible evidence are tracked in [vLLM issue #53687](https://github.com/vllm-project/vllm/issues/53687), in coordination with vLLM's streaming quantization-unit RFC [#53192](https://github.com/vllm-project/vllm/issues/53192).

Refit remains a visible part of the step and an optimization target.

## Training Quality

The two runs above, over their first 900 shared steps:

![Qwen3-30B-A3B-Base GRPO, BF16 versus NVFP4 W4A4 per-token rollout: train/reward, validation/accuracy, train/mean_gen_tokens_per_sample, rollout generation throughput, train/token_mult_prob_error, train/gen_kl_error, train/approx_entropy, and policy training throughput](../assets/nvfp4-pertoken-bf16-vs-w4a4-900steps.png)

Reward, response length, and validation accuracy track the BF16 baseline, and entropy does not collapse. The train-rollout logprob error stays near its ideal value of 1.0 for both runs. Generation KL error is higher under W4A4, which is the expected cost of a quantized rollout and is the metric to watch when extending this path to other models. The two throughput panels show the same tradeoff as the table: faster rollout, slower policy training.

Longer stability validation is ongoing.

## Roadmap

- Reduce refit latency through the native layer-fused MoE parameter loader proposed in [vLLM issue #53687](https://github.com/vllm-project/vllm/issues/53687) and quantization before the expert-parallel gather.
- Add end-to-end coverage for more mapping families and hybrid dense/MoE layouts. Enable vLLM PP>1 after refit handles weights owned by other stages, including coverage for stages with no local NVFP4 targets.
- Add native NVFP4 backward computation.
- Complete longer stability and model-quality studies and publish the training curves.

