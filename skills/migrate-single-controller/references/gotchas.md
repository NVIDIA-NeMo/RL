# Migration Gotchas

High-leverage silent traps that static schema parsing may not catch. When adding a new entry, follow this template:

```markdown
### N. <Short Title>
- **Applies to:** <when this trap triggers>
- **Trap:** <what goes wrong silently or unexpectedly>
- **Fix:** <exact migration action>
```

---

### 1. `in_order` Lookahead Defaults to `1`, Not `0`
- **Applies to:** Any config using `async_rl.sampler.name: in_order` (especially synchronous v1 migrations).
- **Trap:** `InOrderSamplerConfig` reads `max_lookahead_versions` (default `1`) and uses `extra="allow"`. Passing `max_staleness_versions: 0` is silently ignored, leaving lookahead at `1` (off-policy async).
- **Fix:** Always set `async_rl.sampler.max_lookahead_versions: 0` explicitly for strict synchronous parity.

### 2. Controller-Level `in_flight_weight_updates: false` Has No SC Equivalent
- **Applies to:** Enabled legacy async configs (`async_grpo.enabled: true` / `async_ppo.enabled: true`) whose effective `in_flight_weight_updates` is `false` (the inherited default). Does **not** affect synchronous v1 configs migrated with `in_order` + `max_lookahead_versions: 0`.
- **Trap:** Legacy GRPO/PPO waits for pending generations to finish before refit when `false`, whereas SingleController has no controller-level drain gate (distinct from TRT-LLM's engine-level drain).
- **Fix:** Explicitly disclose this refit semantic difference and get user approval before proceeding.

### 3. Broken `${grpo.async_grpo.*}` / `${ppo.async_ppo.*}` Interpolations
- **Applies to:** Configs inheriting from base YAMLs that interpolate legacy async keys (e.g., `examples/configs/grpo_math_1B_trtllm.yaml`).
- **Trap:** Setting `grpo.async_grpo: null` (or `ppo.async_ppo: null`) breaks OmegaConf resolution on those interpolated fields.
- **Fix:** Audit resolved interpolations before nulling and override every affected field explicitly (e.g., under `trtllm_cfg`, replace both `in_flight_weight_updates` and `recompute_kv_cache_after_weight_updates`; if interpolating `${async_rl.recompute_kv_cache_after_weight_updates}`, also define that key explicitly in YAML because OmegaConf resolves interpolations before schema defaults).

### 4. VLM Multimodal Processor Flag (`policy.is_vlm: true`) & `limit_mm_per_prompt`
- **Applies to:** Multimodal / VLM configs migrated from `examples/run_vlm_grpo.py`.
- **Trap:** Legacy `run_vlm_grpo.py` loads the multimodal processor unconditionally, whereas SingleController takes the text-only tokenizer branch unless `policy.is_vlm` is truthy. Also, `limit_mm_per_prompt` is rejected under `policy.generation.vllm_cfg` and must be passed via `vllm_kwargs`.
- **Fix:** Set `policy.is_vlm: true` based on the original entrypoint / VLM intent — never infer it from model architecture fields (text-only runs of hybrid models should keep it unset/`false`). Place `limit_mm_per_prompt` under `policy.generation.vllm_kwargs`, not `vllm_cfg`.

### 5. Inherited `val_period > 0` on Validation-Unsupported Backends
- **Applies to:** Configs using backends/algorithms where SingleController forbids validation (e.g., Megatron generation, TRT-LLM, Dynamo, PPO, colocated mode).
- **Trap:** Base YAMLs (e.g., `grpo_math_1B.yaml`) inherit `val_period: 10`, which never ran in short v1 jobs (`max_num_steps < val_period`) but fails SingleController startup validation. Disabling validation without clearing `val:*` checkpoint ranking or validation early stopping also fails validation.
- **Fix:** If validation was genuinely unreachable in v1 (`max_num_steps < val_period`, `val_at_start: false`, `val_at_end: false`, no validation assertions/early stopping), explicitly set `val_period: 0` and clear any `val:*` `checkpointing.metric_name` (preserve `train:*` rankings). If validation actually ran or is asserted, stop for user approval or report `UNSUPPORTED` per Core Principle #1.

### 6. Non-Colocated Native MCore Refit Rejects Default `refit_timeout_s: 300.0`
- **Applies to:** Non-colocated Megatron generation (`policy.generation.backend: megatron`, `colocated.enabled: false`) using native MCore refit (`refit_transport: mcore`).
- **Trap:** Static CPU config validation passes, but weight-synchronizer construction fails at setup time because `async_rl.generation_fleet_health.refit_timeout_s` defaults to `300.0`.
- **Fix:** Explicitly set `async_rl.generation_fleet_health.refit_timeout_s: null`.

### 7. Missing `data_plane.simple.num_storage_units` on Non-`grpo_math_1B` Base Chains
- **Applies to:** Configs whose inheritance chain does not inherit the `data_plane` block from `examples/configs/grpo_math_1B.yaml` (e.g., certain NeMo-Gym base configs).
- **Trap:** Setting `data_plane.enabled: true` with `backend: simple` passes static `validate_single_controller_config()`, because `SimpleStorageConfig` is only validated when `nemo_rl.data_plane.interfaces.backend_config(cfg.data_plane)` runs at TransferQueue startup — where `num_storage_units` has no default and fails.
- **Fix:** Check the expanded `data_plane` block; if `simple.num_storage_units` is absent, set `data_plane.simple.num_storage_units: ${mul:2, ${cluster.num_nodes}}` (or match the target backend's sizing block) and verify `nemo_rl.data_plane.interfaces.backend_config(master_config.data_plane)` during local CPU validation.

### 8. Legacy `max_generation_failures > 0` Has No 1:1 SC Equivalent
- **Applies to:** Enabled legacy async GRPO configs with effective `grpo.async_grpo.max_generation_failures > 0`.
- **Trap:** Nulling `grpo.async_grpo` removes the legacy batch-worker failure allowance; SC defaults `async_rl.rollout_failure.max_consecutive_dropped_prompts` to `0` (after per-prompt retries `max_infra_attempts_per_prompt: 5`), and nonzero drop budgets or `on_dropped_prompt: replace` are rejected by several SC modes/samplers.
- **Fix:** Do not silently drop or numerically copy `N`. Disclose the semantic difference and ask the user whether to keep SC's fail-fast default or configure a compatible `async_rl.rollout_failure` policy.

### 9. Inherited `needs_offload: true` Crashes Non-Colocated SGLang on Step 2 Refit
- **Applies to:** Non-colocated SGLang configs (`policy.generation.backend: sglang`, `colocated.enabled: false`) inheriting from `examples/configs/grpo_math_1B_sglang.yaml` (which defaults `needs_offload: true`, `cpu_weight_backup: true`).
- **Trap:** Static CPU validation passes and step 1 succeeds, but SC calls `resume_memory_occupation(tags=['weights'])` during refit without prior offload, crashing SGLang with `KeyError: 'weights'`.
- **Fix:** Explicitly set `policy.generation.sglang_cfg.sglang_server_config.needs_offload: false` and `cpu_weight_backup: false` (matching `examples/configs/grpo_math_1B_sglang_single_controller.yaml`).

### 10. Lowering `max_inflight_prompts` Also Throttles Validation Concurrency
- **Applies to:** Configs with validation enabled where `async_rl.max_inflight_prompts` is lowered (e.g., to match a small `grpo.num_prompts_per_step`) or where validation (`n=1`) has more generation replicas than `max_inflight_prompts` (default `32`).
- **Trap:** `async_rl.max_inflight_val_prompts` defaults to `None`, which falls back to `async_rl.max_inflight_prompts` (`nemo_rl/algorithms/single_controller.py`). Lowering `max_inflight_prompts` (e.g., to `2` or `4`) silently starves validation across the remaining generation replicas.
- **Fix:** When lowering `max_inflight_prompts` (or when validation needs higher concurrency to saturate generation), explicitly set `async_rl.max_inflight_val_prompts` (e.g., `32` or `>=` generation replica count).

### 11. Multi-Mini-Step v1 Configs (`P * G > GBS`) Require Explicit Batch-Semantics Choice
- **Applies to:** Legacy v1 configs where `grpo.num_prompts_per_step * grpo.num_generations_per_prompt > policy.train_global_batch_size` (multiple optimizer steps per GRPO step in v1).
- **Trap:** SingleController enforces `num_prompts_per_step * num_generations_per_prompt == train_global_batch_size` (one optimizer step per SC step). Silently changing either side alters optimization or refit cadence.
- **Fix:** Stop and ask the user to choose: (a) shrink `grpo.num_prompts_per_step` to `GBS / G` and scale step-based settings (`max_num_steps`, `val_period`, `save_period`, `lr_warmup_iters`, and launcher `MAX_STEPS` / `STEPS_PER_RUN`) by the same factor to preserve `GBS`, total samples, and total optimizer updates (with more frequent refits), or (b) raise `policy.train_global_batch_size` to `P * G` to keep the original step count (fewer optimizer updates).
