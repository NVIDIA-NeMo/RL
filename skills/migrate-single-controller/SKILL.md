---
name: migrate-single-controller
description: Migrate a NeMo-RL legacy v1 RL YAML config (run_grpo.py, run_ppo.py, run_vlm_grpo.py, run_grpo_nemo_gym.py) to the v2 SingleController runtime (examples/run_single_controller.py).
when_to_use: Migrating a legacy v1 GRPO/PPO/DAPO/MOPD/VLM/Gym YAML config to SingleController (v2); checking SingleController compatibility; validating a migrated config or comparing v1 vs SingleController runs.
---

# Migrating Legacy v1 RL Configs to SingleController (v2)

**Single source of truth:** Read `fern/versions/nightly/pages/guides/single-controller.md` (and its linked exemplar YAMLs) for live SingleController schema, backend/algorithm support, sampler modes, placement rules, and legacy async field mapping. Use `examples/run_single_controller.py` as the public launcher and live validation entrypoint.

## Core Principles

1. **Preserve training semantics and hardware geometry.** Never silently change batch-size math, parallelism, GPU/node count, sync vs async intent, or validation/early-stopping behavior. If migration cannot preserve them — including splitting a colocated config into disaggregated training and generation GPUs (which may require adjusting GPU topology, parallelism such as TP/PP/CP/EP or `segment_size`, or node count, and changes training DP and generation capacity even when total GPUs stay the same) — stop, explain the proposed changes, and ask the user before editing (and note that sharing a prior run log or W&B link helps check whether the proposed topology and parallelism changes are feasible).
2. **Never infer config geometry from filenames.** Always inspect the resolved effective config together with actual launch CLI overrides rather than trusting filenames for parallelism, GPU counts, or backends.
3. **Preserve user paths and naming.** Edit in place or write to a new file as requested — never force filename conventions or rename experiment/log/checkpoint paths unless asked.
4. **Protect shared parent YAMLs.** If editing a shared parent YAML, find all transitive `defaults:` dependents first (inheriting `async_rl` reclassifies children as SingleController) and decouple or co-migrate affected children so untouched configs stay identical.

## 4-Step Workflow

### Step 1: Inspect the Effective v1 Config & Check Compatibility

1. Snapshot the resolved v1 config with actual launch CLI overrides:

   ```bash
   uv run python skills/migrate-single-controller/scripts/sc_config.py dump -o /tmp/v1.json <yaml> [overrides...]
   ```

   Add `--no-sync` to `uv run` if your venv is already provisioned. Use `uv run python tools/config_cli.py expand <yaml>` only when inspecting raw `${...}` interpolations.
2. Check compatibility (algorithm, generation backend, parallelism/placement, batch math, validation/feature constraints) against `fern/versions/nightly/pages/guides/single-controller.md` and [references/gotchas.md](references/gotchas.md). If blocked or a semantic trade-off requires approval, stop and explain why.
3. Read effective legacy async settings from `/tmp/v1.json` and check raw YAML / `expand` output for `${grpo.async_grpo.*}` or `${ppo.async_ppo.*}` interpolations before nulling those blocks.

### Step 2: Convert the YAML

Follow `fern/versions/nightly/pages/guides/single-controller.md`:

1. Null legacy async block: `grpo.async_grpo: null` (or `ppo.async_ppo: null`).
2. Enable data plane: `data_plane.enabled: true`.
3. Add `async_rl:` (sampler, lookahead/staleness, streaming and buffer sizing).
4. Configure `policy.generation` backend and placement.
5. If checkpointing is enabled (in YAML or CLI), set `checkpointing.save_data_plane: true` (except `msc://` paths).

### Step 3: Compare & Validate Locally

1. **Compare resolved `key: value` configs (before vs. after):**

   ```bash
   uv run python skills/migrate-single-controller/scripts/sc_config.py diff /tmp/v1.json <yaml> [overrides...]
   ```

   Use the intended v2 launch overrides and clean up `/tmp/v1.json` afterward. Audit every `Added`, `Removed`, and `Changed` line; investigate any unintended change. (Report as **not run** if `.venv` is unavailable; resolved diffs do not catch omitted-key schema defaults.)

2. **Run SingleController CPU static validation and config minimization check (with v2 CLI overrides):**

   ```bash
   uv run python skills/migrate-single-controller/scripts/sc_config.py validate <yaml> [overrides...]
   uv run python tools/config_cli.py minimize-check <yaml>
   ```

   If you edited a shared parent YAML, also validate affected child configs with their own entrypoints and overrides. If `sc_config.py validate` fails due to upstream drift or omits checks needed by the recipe, trace `examples/run_single_controller.py` for the current CPU checks; do not edit `sc_config.py` during a recipe migration, and remind the user to report any helper drift to the repository developers.

3. **Coverage boundary:** CPU checks do **not** cover runtime resource placement, post-tokenizer derived generation checks, runtime `save_data_plane` setup checks, weight-synchronizer construction (e.g., native MCore refit timeout), or unwired sparse refit transports (`vllm_zmq_sparse` / `vllm_s3_sparse`), so a local pass is not runtime or convergence proof.

### Step 4: Switch Launcher & Offer Smoke Comparison

```bash
uv run examples/run_single_controller.py --config <yaml> [overrides...]
```

- If also updating a companion `.sh` launch/test script, switch the launcher, check for delegated wrapper `.sh` scripts that call it, and preserve existing metric assertions and `checkpointing.metric_name` unless verified absent in SC emitters (e.g., legacy sync `timing/train/prepare_for_generation/transfer_and_update_weights` → `timing/train/weight_sync`). Also audit `--require-tag-prefix` flags and `RUN_LOG` `grep` assertions against actual SC output so checks neither fail on renamed prefixes nor pass vacuously (`0 == 0`).
- When migrating an in-repo recipe, grep `fern/versions/nightly/` and `tests/` for references to the recipe YAML/script so launch commands and guide prose stay in sync (leave frozen `docs/` untouched on `main`).

- Summarize the resolved config diff and any semantic caveats.
- Offer a short v1 vs. v2 smoke comparison (e.g., scaled-down batch size, nodes, or steps).
- For W&B comparisons, align runs on `nemo_rl/step` (or cumulative samples / optimizer updates if step count or GBS changed) and inspect full metric trajectories, not just averages or endpoints. Never claim convergence without E2E runs.
