# Native Megatron-LM migration draft

This draft removes the standalone Megatron Bridge distribution and pins
Megatron-LM at `8509306a8f72509f7758f6b342b8a0ee76d4f14e`, the head of [native PEFT #9765](https://github.com/NVIDIA/Megatron-LM/pull/9765). The code targets that PR's APIs as the expected merged interface; the upstream PR is still unmerged and the pin must move to main after it lands. It is not ready for
production use or a feature-parity claim. Only focused local CPU and static
checks have been run; the GPU/Ray worker lifecycle remains unvalidated.

## Ownership and lifecycle

| RL responsibility | Native owner and integration |
| --- | --- |
| HF architecture and mappings | MLM `megatron.bridge.AutoBridge.get_model_config`, `conversion` modules |
| Model construction | Builder-backed `ModelConfig`; native bridge `build_distributed_models` preserves marked FP32 tensors through wrapping |
| Configuration | `PretrainConfigContainer.finalize()` derives and validates native runtime defaults; flat transformer overrides in RL YAML are routed into the nested transformer config |
| Worker initialization | Register the typed config, then call `initialize_megatron(training=True)` with external GPU mapping and signal handlers disabled |
| Optimizer and scheduler | Core parameter-group overrides (including draft and μP), Core optimizer, native sample-count scheduler |
| Forward/backward | RL retains its actor/reference/critic roles, algorithm loop, packing, microbatch and loss normalization; native callbacks handle gradient synchronization |
| Checkpoints | Native explicit per-load selectors and progress opt-in; reference/draft loads cannot replace policy progress or RNG; saves pass their destination per call |
| LoRA | `cfg.model.peft = LoRAConfig(...)`, native `apply_lora` before DDP/optimizer creation, and native `checkpoint_kwargs` for adapter-only saves/resumes |
| Teardown | Drain native async saves, destroy communication groups, then reset native runtime, microbatch and rerun state |
| Critic projection | RL owns the small scalar output head, retaining its original Apache-2.0 source attribution |

```mermaid
flowchart LR
    YAML[RL policy configuration] --> CFG[MLM typed configuration]
    CFG --> INIT[Native runtime and process groups]
    HF[MLM HF bridge] --> MODEL[Native model builder]
    INIT --> MODEL
    MODEL --> OPT[Core optimizer and native scheduler]
    OPT --> LOOP[RL actor / reference / critic loop]
    LOOP --> CKPT[Native checkpoint save and resume]
```

The direct submodule is `3rdparty/Megatron-LM`; the mcore extra requests
`megatron-core[bridge,training,dev]` plus explicit Transformer Engine and SSM
kernels. `megatron.core`, `megatron.training`, and `megatron.bridge` must resolve
from that checkout. Remove any previously installed standalone Bridge package
when updating an existing environment; the new lock contains no such package.

Required dependency changes include Transformers 5.21.1, FlashInfer 0.7.6,
FlashAttention-4 b34, Emerging Optimizers 0.5.0, and NVIDIA Resiliency Extension
0.7.1. Other backend-specific Transformers and FlashInfer selections are kept.
The existing tokenizer fallback was checked against the 5.21.1 source.

## Checkpoint compatibility and blocked workflows

- **Legacy standalone Bridge checkpoints and resumes:** native bridge loading
  requires builder-backed model metadata. This draft rejects legacy provider
  metadata, including policy resumes, rather than reinterpreting it. A native
  model/config migration and old scheduler-counter migration are still needed.
  HF conversion caches now use an `mlm/` subdirectory under the configured cache
  root so old conversions are retained and not reused accidentally. The
  `megatron_bridge` input-format spelling is retained for native builder-backed
  checkpoints; it does not imply legacy metadata compatibility.
- **PEFT/LoRA:** native training, warm-start and resume paths are implemented against #9765, without PEFT execution tests. The base is loaded before adapters are attached; resumed adapters take precedence over the warm-start donor. The reference uses zero adapters or the original donor, with an independent transformer config and no policy progress/RNG restoration. Adapter-only saves include native mutable FP8/router state and any additional trainable critic/draft parameters. Existing `policy.megatron_cfg.peft` settings map to native `model.peft`; use an explicit nonempty target list. Legacy adapter metadata, automatic all-linear targeting, HF adapter/merged-model export and rollout refits remain unsupported. Setup also rejects `freeze_config` and fused linear-logprob combinations; native validation handles the remaining unsupported precision/parallelism combinations. See the [LoRA guide](lora.md).
- **ModelOpt/QARL:** the quantized worker fails before calibration or cache
  publication, and the quantized export entry point fails explicitly. The
  pinned native bridge converter does not persist/restore ModelOpt reconstruction
  state. Saving only quantized tensors would produce an unusable cache. See
  [native conversion checkpoint code](https://github.com/NVIDIA/Megatron-LM/blob/8509306a8f72509f7758f6b342b8a0ee76d4f14e/megatron/bridge/conversion/checkpoint.py).
- **Checkpoint selectors:** direct `iter_N` paths become explicit root/iteration
  selections. Direct release or arbitrary directory names are unavailable through
  the native training loader. Iteration zero is allowed only when the root tracker
  also selects zero, because the pinned selector tests the step by truthiness.
  See [native checkpointing](https://github.com/NVIDIA/Megatron-LM/blob/8509306a8f72509f7758f6b342b8a0ee76d4f14e/megatron/training/checkpointing.py).
- **Draft-specific LR override on resume:** native `override_opt_param_scheduler`
  replaces per-group LR bounds with the policy bounds. The adapter rejects such a
  resume when it would erase a distinct draft LR; use checkpoint scheduler settings
  until native override handling preserves those groups.
- **Conversion/storage limits:** native conversion currently uses local filesystem
  checkpoint paths; MSC conversion and destructive `low_memory_save` are not
  supplied by this port. Ordinary export uses native loading with explicit target
  topology; CPU export clears sequence, virtual-pipeline, and uneven-pipeline
  settings when collapsing to one rank.

## Focused validation and next checks

The original 42 focused tests used MLM main `9acc2187275dc4e9462221417b53ad09082e92f3` in an isolated Python 3.13 environment with CPU Torch 2.15. The #9765 integration received source review, Python compilation, formatting/lint and lockfile checks only; no PEFT tests were run. This is deliberately not the locked CUDA environment (Torch
2.13). Tests exercise real native config construction/finalization/YAML round-trip,
scheduler sample counts, draft scheduler trajectories and tiny updates, CPU RNG
restoration, and scalar critic forward/backward math. Checkpoint role selectors
and conversion publication tests use explicit call doubles; they do not establish
checkpoint tensor restoration or distributed correctness.

Dependency resolution succeeds with uv 0.13.6. Installed metadata points to the
direct MLM editable checkout and no standalone Bridge distribution is present.
Actual Core/training imports pass. Full `AutoBridge` import in this TE-free CPU
environment fails in native Beam attention initialization; bridge source ownership
is checked statically, and GPU bridge import remains required.

Before considering this draft ready, validate the locked CUDA environment and
native bridge import; then small actor/reference/critic setup, one optimizer step,
save/resume including scheduler and RNG, refit/export, and Ray async-save teardown.
The migrated multimodal and broader worker tests have not been run. No model
weights, distributed RL runs, convergence/performance campaigns, containers or
cluster jobs were used for this draft. These follow-up checks are proposals, not
runs performed by this change.
