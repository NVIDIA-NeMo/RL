---
name: dry-run-validate
license: Apache-2.0
description: Pre-flight dry-run validation for NeMo-RL SingleController recipes. Runs the deterministic Tier 1 (config expansion, compatibility, topology, Slurm allocation, DP/batch alignment) and Tier 2 (analytical VRAM + KV-cache with PyTorch CUDA context margin) script, then performs an LLM semantic audit on the fully-expanded config to emit a GO / GO WITH WARNINGS / NO-GO verdict before submitting a job.
when_to_use:
  - "dry run this recipe"
  - "validate this config before sbatch"
  - "check if this config will OOM"
  - "pre-flight check for nemo-rl"
  - "will this recipe fit on my allocation"
  - "audit this expanded config"
allowed-tools: Bash Read Grep Glob
---

# dry-run-validate

Run this before submitting a NeMo-RL SingleController job (`sbatch ray.sub` or `run_single_controller.py`) to catch configuration errors and assess memory risk before allocating GPUs.

Workflow:
1. **Preflight checks (`tools/dry_run_validate.py`)** — emits Tier 1 + Tier 2 checks and the resolved `expanded_config.yaml`.
2. **LLM Semantic Audit** — inspects `report.json` and `expanded_config.yaml` for silent-degradation, inheritance, and cross-module issues, then gives a final verdict.

## Step 1: Run the Validator

```bash
OUT_DIR=$(mktemp -d /tmp/nrl-dry-run-XXXXXX)
./tools/dry_run_validate.py \
  --config <path/to/recipe.yaml> \
  [hydra.override=value ...] \
  --output-dir "$OUT_DIR" \
  [--gpu-type h100|h200|b200|a100|a100-40|h100-nvl|gb200|l40s | --gpu-vram-gb <GiB>] \
  [--cuda-context-gb 2.5] [--safety-margin 0.10] \
  [--model-config <path/to/config.json>] \
  [--slurm-nodes <N> --slurm-gpus-per-node <G> [--dedicated-ray-head]]
```

- Pass `--slurm-nodes` and `--slurm-gpus-per-node` when the allocation is known. Add `--dedicated-ray-head` only when the job reserves a separate head node. The validator also reads `DEDICATED_RAY_HEAD=1` from the environment.
- Pass `--gpu-type` or `--gpu-vram-gb` on CPU-only login nodes if the target GPU is not an 80 GiB H100 (on GPU nodes, `nvidia-smi` auto-detects VRAM).
- Pass `--model-config` if Hugging Face `config.json` is not discoverable via `policy.model_name`, `$NEMO_RL_MODEL_CACHE`, or `$HF_HOME`.

Read the text and JSON reports first. If expansion failed, report NO-GO with the error and stop. Only successful expansion produces the YAML needed for Step 3.

## Step 2: Evaluate Configuration and Memory Checks

Read `$OUT_DIR/report.json` (or `$OUT_DIR/report.txt`):
- **Blocking checks** — Invalid configuration, impossible resource layouts and malformed model metadata still produce **NO-GO**. Estimated memory use alone never blocks a launch.
- **Rollout memory** — Report **GO WITH WARNINGS** if automatic sizing leaves no space for cache, if an explicit cache plus weights and runtime may exceed GPU capacity, or if the cache may hold fewer than four full sequences. Check actual allocation and concurrency on the target GPU.
- **Training memory** — Treat `policy_vram` as an order-of-magnitude estimate at the configured token budget. Use the reported severity, which compares the unrounded peak including CUDA context against per-GPU capacity. The existing `--safety-margin` reserves a fraction of capacity (default 0.10). Report the estimated peak, capacity and headroom after the margin.

| Estimated training peak | Policy check | Verdict if no other issue applies |
|---|---|---|
| Below capacity minus the margin | `PASS` | **GO** |
| From capacity minus the margin through physical capacity, inclusive | `WARN` | **GO WITH WARNINGS** |
| Above physical capacity | `WARN` | **GO WITH WARNINGS** |

On an 80 GiB GPU with the default margin, estimates at or above 72 GiB warn. Highlight high OOM risk above 80 GiB. PEFT, quantization, offloading and temporary buffers can change actual usage. Measure a representative step including backward and optimizer updates before scaling up.

- **Megatron logits** — With `policy.megatron_cfg.use_fused_linear_logprobs=false`, the model produces the full local logits before `policy.logprob_chunk_size` limits loss processing. With fusion enabled, the projection uses `policy.megatron_cfg.fused_linear_logprobs_chunk_size`. An FP32 output head requires the unfused path. Top-k or top-p filtering can also cast the full logits to FP32 before chunking when sampler replay is off, including a single sequence that fills a packed batch. With dynamic batching, each row can contribute a full chunk up to the local token budget. Backward buffers, storage reuse and allocator reservations can change the measured peak.
- **Validation coverage** — If the report says production checks were skipped after an import error, flag the reduced coverage and verify the missing rules in Step 3. Classic recipes skip SingleController checks by design.

## Step 3: LLM Semantic Audit of `expanded_config.yaml`

Inspect `$OUT_DIR/expanded_config.yaml` and `defaults_chain` from `report.json`:
1. **Inheritance & Overwrite Hazards:** Flag `checkpointing.checkpoint_dir`, `logger.log_dir`, or `logger.wandb.name`/`project` still inherited from a parent recipe in `defaults_chain`. Check each training and validation dataset’s name, path and environment after filling omitted keys from the dataset defaults.
2. **Sequence length and truncation** — If `data.max_input_seq_length` is null, flag the prompt length as unverified. Otherwise compare `data.max_input_seq_length + policy.generation.max_new_tokens` with `policy.max_total_sequence_length` and the active generation limit under `policy.generation`. Use `vllm_cfg.max_model_len` for vLLM, `sglang_cfg.context_length` for SGLang and `mcore_generation_config.max_model_len` for Megatron. For TRT-LLM check `trtllm_cfg.max_model_len`. For dynamic batching and sequence packing, check token budgets for active passes. Include the log-probability budget when vLLM calibrates FP8 KV scales during refit, even if both log-probability passes are skipped.
3. **Model Family, Precision & Backend:** For MoE (`model_arch.num_experts > 0`), check `expert_model_parallel_size`, `expert_tensor_parallel_size`, `freeze_moe_router`, and vLLM `expert_parallel_size`. Verify precision/refit settings (`policy.precision`, `fp8_cfg`, `vllm_cfg.precision`, `refit_prequantize`, `kv_cache_dtype`) and NeMo-Gym flags (`expose_http_server`, `uses_reasoning_parser`, `config_paths`).
4. **Async RL and cache capacity** — Check the sampler, allowed staleness and buffered rollouts. Compare the minimum streaming groups with prompts per step. Multiply in-flight prompts by generations per prompt before comparing with full-sequence capacity across engines. If estimates are missing, report memory and concurrency as unverified. If metadata is missing, supply it and rerun. For unsupported backends, verify capacity separately before giving an unqualified GO.
5. **Spot-Check Live Constraints:** If a flag combination looks suspicious (especially on CPU-only fallback), check `validate_single_controller_config()` in `nemo_rl/algorithms/single_controller_utils/config.py`, `nemo_rl/config/validation/incompatible_checks/`, and `nemo_rl/config/validation/unsupported_checks/`.

## Step 4: Final Verdict

Apply these rules in order and report the first matching verdict.

1. **NO-GO** for any `FAIL` or confirmed blocker from the audit.
2. **GO WITH WARNINGS** for any remaining `WARN`, audit risk or unverified required check. This includes missing or skipped memory estimates, unsupported rollout backends and incomplete production validation. The CLI exits zero on warnings alone and nonzero for a failed check.
3. **GO** when the applicable checks passed and the audit found no unresolved risks. A passing estimate cannot guarantee that a workload will fit.

End with a concise report grounded in the available artifacts.

- **Verdict:** `GO`, `GO WITH WARNINGS`, or `NO-GO`
- **Summary** — Give the cluster split, `policy_dp`, replicas and Slurm match. Label training VRAM and rollout KV-cache capacity as estimates. Report any measured peaks separately.
- **Semantic Audit Findings:** Flat list ordered by severity (`Blocker`, `Risk`, `Note`) with exact dotted keys and concrete Hydra override fixes.
- **Artifacts:** `$OUT_DIR` path (`expanded_config.yaml`, `report.json`).
