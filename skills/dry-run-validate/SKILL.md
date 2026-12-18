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

- Pass `--slurm-nodes` and `--slurm-gpus-per-node` when the allocation is known. Add `--dedicated-ray-head` only when the job reserves a separate head node. The validator also reads `DEDICATED_RAY_HEAD=1` from the environment.
- Pass `--gpu-type` or `--gpu-vram-gb` on CPU-only login nodes if the target GPU is not an 80 GiB H100 (on GPU nodes, `nvidia-smi` auto-detects VRAM).
- Pass `--model-config` if Hugging Face `config.json` is not discoverable via `policy.model_name`, `$NEMO_RL_MODEL_CACHE`, or `$HF_HOME`.

Read the text and JSON reports first. If expansion failed, report NO-GO with the error and stop. Only successful expansion produces the YAML needed for Step 3.

## Step 2: Evaluate Deterministic Tier 1 & Tier 2 Results

Read `$OUT_DIR/report.json` (or `$OUT_DIR/report.txt`):
- **Tier 1 `FAIL`:** Config expansion, outdated keys, SingleController incompatibilities, Slurm/topology mismatches, parallelism non-divisibility, or batch/dynamic-batching misalignment. Forces **NO-GO**.
- **Tier 2** — A policy estimate above physical VRAM or a rollout pool too small for one full sequence forces NO-GO. Treat a policy estimate inside the safety margin as a warning and report the remaining headroom.
- **Validation coverage** — If the report says production checks were skipped after an import error, flag the reduced coverage and verify the missing rules in Step 3. Classic recipes skip SingleController checks by design.

## Step 3: LLM Semantic Audit of `expanded_config.yaml`

Inspect `$OUT_DIR/expanded_config.yaml` and `defaults_chain` from `report.json`:
1. **Inheritance & Overwrite Hazards:** Flag `checkpointing.checkpoint_dir`, `logger.log_dir`, or `logger.wandb.name`/`project` still inherited from a parent recipe in `defaults_chain`. Check each training and validation dataset’s name, path and environment after filling omitted keys from the dataset defaults.
2. **Sequence length and truncation** — Compare `data.max_input_seq_length + policy.generation.max_new_tokens` with `policy.max_total_sequence_length` and the active generation limit under `policy.generation`. Use `vllm_cfg.max_model_len` for vLLM, `sglang_cfg.context_length` for SGLang and `mcore_generation_config.max_model_len` for Megatron. For dynamic batching, check that training and log-probability token budgets cover the maximum sequence.
3. **Model Family, Precision & Backend:** For MoE (`model_arch.num_experts > 0`), check `expert_model_parallel_size`, `expert_tensor_parallel_size`, `freeze_moe_router`, and vLLM `expert_parallel_size`. Verify precision/refit settings (`policy.precision`, `fp8_cfg`, `vllm_cfg.precision`, `refit_prequantize`, `kv_cache_dtype`) and NeMo-Gym flags (`expose_http_server`, `uses_reasoning_parser`, `config_paths`).
4. **Async RL and cache capacity** — Check the sampler, allowed staleness and buffered rollouts. Compare the minimum streaming groups with prompts per step. Multiply in-flight prompts by generations per prompt before comparing with full-sequence capacity across engines. If estimates are missing, report memory and concurrency as unverified. If metadata is missing, supply it and rerun. For unsupported backends, verify capacity separately before giving an unqualified GO.
5. **Spot-Check Live Constraints:** If a flag combination looks suspicious (especially on CPU-only fallback), check `validate_single_controller_config()` in `nemo_rl/algorithms/single_controller_utils/config.py` and `nemo_rl/config/validation/unsupported_checks/`.

## Step 4: Final Verdict

End with a concise report grounded in `report.json` and `expanded_config.yaml`:
- **Verdict:** `GO`, `GO WITH WARNINGS`, or `NO-GO`
- **Deterministic Summary:** Cluster split, `policy_dp`/replicas, Slurm match, policy VRAM breakdown, and rollout VRAM/KV-cache capacity.
- **Semantic Audit Findings:** Flat list ordered by severity (`Blocker`, `Risk`, `Note`) with exact dotted keys and concrete Hydra override fixes.
- **Artifacts:** `$OUT_DIR` path (`expanded_config.yaml`, `report.json`).
