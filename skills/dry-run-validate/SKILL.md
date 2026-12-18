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

Run this before submitting a NeMo-RL SingleController job (`sbatch ray.sub` or `run_single_controller.py`) so misconfigurations and OOMs fail in seconds on CPU instead of after cluster initialization.

Workflow:
1. **Deterministic Gate (`tools/dry_run_validate.py`)** — emits Tier 1 + Tier 2 checks and the resolved `expanded_config.yaml`.
2. **LLM Semantic Audit** — inspects `report.json` and `expanded_config.yaml` for silent-degradation, inheritance, and cross-module issues, then gives a final verdict.

## Step 1: Run the Deterministic Validator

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

- Pass `--slurm-nodes`, `--slurm-gpus-per-node`, and `--dedicated-ray-head` whenever a target Slurm allocation or `DEDICATED_RAY_HEAD=1` is known.
- Pass `--gpu-type` or `--gpu-vram-gb` on CPU-only login nodes if the target GPU is not an 80 GiB H100 (on GPU nodes, `nvidia-smi` auto-detects VRAM).
- Pass `--model-config` if Hugging Face `config.json` is not discoverable via `policy.model_name`, `$NEMO_RL_MODEL_CACHE`, or `$HF_HOME`.

Artifacts written to `$OUT_DIR`: `report.txt`, `report.json`, and `expanded_config.yaml`.

## Step 2: Evaluate Deterministic Tier 1 & Tier 2 Results

Read `$OUT_DIR/report.json` (or `$OUT_DIR/report.txt`):
- **Tier 1 `FAIL`:** Config expansion, outdated keys, SingleController incompatibilities, Slurm/topology mismatches, parallelism non-divisibility, or batch/dynamic-batching misalignment. Forces **NO-GO**.
- **Tier 2 `FAIL`:** Policy or rollout VRAM exceeds GPU budget after CUDA context and safety margin, or `< 1` full sequence fits in vLLM KV cache. Forces **NO-GO** unless targeting a larger GPU or changing parallelism/memory settings.
- **CPU-only login nodes:** If `sc_validator` logs `INFO` (missing `ray`/`torch`), `validate_single_controller_config()` ran in lightweight fallback mode; check cross-section flag rules extra carefully in Step 3.

## Step 3: LLM Semantic Audit of `expanded_config.yaml`

Inspect `$OUT_DIR/expanded_config.yaml` and `defaults_chain` from `report.json`:
1. **Inheritance & Overwrite Hazards:** Flag `checkpointing.checkpoint_dir`, `logger.log_dir`, or `logger.wandb.name`/`project` still inherited from a parent recipe in `defaults_chain`. Verify `data.train.data_path` and `data.default.dataset_name` match the task/env.
2. **Sequence Length & Truncation:** Compare `data.max_input_seq_length + policy.generation.max_new_tokens` against `policy.max_total_sequence_length` and `policy.generation.vllm_cfg.max_model_len`. Confirm `train_mb_tokens`/`logprob_mb_tokens >= max_total_sequence_length` when dynamic batching is enabled.
3. **Model Family, Precision & Backend:** For MoE (`model_arch.num_experts > 0`), check `expert_model_parallel_size`, `expert_tensor_parallel_size`, `freeze_moe_router`, and vLLM `expert_parallel_size`. Verify precision/refit settings (`policy.precision`, `fp8_cfg`, `vllm_cfg.precision`, `refit_prequantize`, `kv_cache_dtype`) and NeMo-Gym flags (`expose_http_server`, `uses_reasoning_parser`, `config_paths`).
4. **Async RL & KV-Cache Concurrency:** Compare `async_rl` (`sampler.name`, `max_staleness_versions`, `min_groups_for_streaming_train`, `max_inflight_prompts`, `max_buffered_rollouts`) against `num_prompts_per_step * num_generations_per_prompt` and Tier 2 `max_concurrent_full_seqs_per_engine * gen_num_engines`.
5. **Spot-Check Live Constraints:** If a flag combination looks suspicious (especially on CPU-only fallback), check `validate_single_controller_config()` in `nemo_rl/algorithms/single_controller_utils/config.py` and `nemo_rl/config/validation/unsupported_checks/`.

## Step 4: Final Verdict

End with a concise report grounded in `report.json` and `expanded_config.yaml`:
- **Verdict:** `GO`, `GO WITH WARNINGS`, or `NO-GO`
- **Deterministic Summary:** Cluster split, `policy_dp`/replicas, Slurm match, policy VRAM breakdown, and rollout VRAM/KV-cache capacity.
- **Semantic Audit Findings:** Flat list ordered by severity (`Blocker`, `Risk`, `Note`) with exact dotted keys and concrete Hydra override fixes.
- **Artifacts:** `$OUT_DIR` path (`expanded_config.yaml`, `report.json`).
