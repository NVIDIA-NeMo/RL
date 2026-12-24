---
name: migrate-single-controller
description: Migrate a NeMo-RL legacy v1 RL YAML config (run_grpo.py, run_ppo.py, run_vlm_grpo.py, run_grpo_nemo_gym.py) to the v2 SingleController runtime (examples/run_single_controller.py).
when_to_use: Migrating a legacy v1 GRPO/PPO/DAPO/MOPD/VLM/Gym YAML config to SingleController (v2); checking SingleController compatibility; validating a migrated config or comparing v1 vs SingleController runs.
---

# Migrating Legacy v1 RL Configs to SingleController (v2)

**Single source of truth:** Read `fern/versions/nightly/pages/guides/single-controller.md` (and its linked exemplar YAMLs) for live SingleController schema, backend/algorithm support, sampler modes, placement rules, and legacy async field mapping. Use `examples/run_single_controller.py` as the public launcher and live validation entrypoint.

## Core Principles

1. **Preserve training semantics and hardware geometry.** Never silently change batch-size math, parallelism, GPU/node count, sync vs async intent, or validation/early-stopping behavior. If migration cannot preserve them — including splitting a colocated config into disaggregated training and generation GPUs (which changes training DP and generation capacity even when total GPUs stay the same) — stop, explain why, and ask the user before editing.
2. **Never infer config geometry from filenames.** Always inspect the resolved effective config together with actual launch CLI overrides rather than trusting filenames for parallelism, GPU counts, or backends.
3. **Preserve user paths and naming.** Edit in place or write to a new file as requested — never force filename conventions or rename experiment/log/checkpoint paths unless asked.
4. **Protect shared parent YAMLs.** If editing a shared parent YAML, find all transitive `defaults:` dependents first (inheriting `async_rl` reclassifies children as SingleController) and decouple or co-migrate affected children so untouched configs stay identical.

## 4-Step Workflow

### Step 1: Inspect the Effective v1 Config & Check Compatibility

1. Expand inheritance to inspect the effective v1 config:

   ```bash
   uv run python tools/config_cli.py expand <yaml>
   ```

   Note: `expand` merges `defaults:` inheritance but leaves `${...}` interpolations unresolved (add `--no-sync` if your venv is already provisioned). Account for all actual launch CLI overrides (e.g., cluster size, checkpointing, step limits) to evaluate the true effective config.
2. Check compatibility (algorithm, generation backend, parallelism/placement, batch math, validation/feature constraints) against `fern/versions/nightly/pages/guides/single-controller.md` before editing. If blocked, stop and explain why.
3. Before nulling legacy async blocks, record effective legacy async settings (including inherited defaults) and check for `${grpo.async_grpo.*}` or `${ppo.async_ppo.*}` interpolations.

### Step 2: Convert the YAML

Follow `fern/versions/nightly/pages/guides/single-controller.md`:

1. Null legacy async block: `grpo.async_grpo: null` (or `ppo.async_ppo: null`).
2. Enable data plane: `data_plane.enabled: true`.
3. Add `async_rl:` (sampler, lookahead/staleness, streaming and buffer sizing).
4. Configure `policy.generation` backend and placement.
5. If checkpointing is enabled (in YAML or CLI), set `checkpointing.save_data_plane: true` (except `msc://` paths).
6. Check [references/gotchas.md](references/gotchas.md) for high-leverage silent traps.

### Step 3: Validate Locally (Know What Each Check Covers)

1. **Inspect inheritance & diffs:** `tools/config_cli.py expand` / `compare` check YAML inheritance only (no SingleController validation; `compare` exits `0` even on diffs — always read stdout).
2. **Run CPU config validation (with actual CLI overrides):** Trace the loading/validation path of `examples/run_single_controller.py`: register resolvers → load YAML + apply real CLI overrides → resolve interpolations → SC `validate_config` → `validate_single_controller_config` → generation backend `validate_settings` + loss build. (If you edited a shared parent YAML, also validate any affected child configs.)
3. **Coverage boundary:** CPU checks do **not** cover setup-time resource placement or weight-synchronizer construction (e.g., native MCore refit deadline), so a static pass is not runtime or convergence proof.

### Step 4: Switch Launcher & Offer Smoke Comparison

Launch with:

```bash
uv run examples/run_single_controller.py --config <yaml> [overrides...]
```

Report what changed and any semantic caveats. Ask the user whether they want to run a quick smoke comparison against v1 (e.g., temporarily scaling down batch size, nodes, or steps for fast turnaround). If comparing runs in W&B, align on `nemo_rl/step` and inspect full step-by-step trajectories across all relevant metrics (not just averages or endpoints). Never claim convergence is verified if E2E runs were not executed.
