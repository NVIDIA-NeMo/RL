# Unsupported feature checks

## Decide what belongs here

Use `nemo_rl/config/validation/unsupported_checks/` when a feature or combination is valid in principle but NeMo-RL has no implementation for the selected path. The final config must contain enough information to decide. For example, DPO cannot use dynamic batching.

- **Keep incompatible configuration checks out of `unsupported_checks/`.** Conflicting settings and missing prerequisites belong in [incompatible config checks](incompatible-config-checks.md). For example, Automodel PP lacks LoRA support, so check that combination here. A pipeline schedule with fewer microbatches than stages violates a scheduling requirement, so validate it separately.
- Use the schema for types, names and value ranges. Validate required inputs, metadata and shape or batch alignment where the schema or setup code defines them. Check conditions that depend on actual data, hardware or initialized objects at runtime.
- For a feature with both a support restriction and a prerequisite, check each in its own place. For example, `generation.py` checks that Megatron generation uses router replay only on SingleController. The requirement to enable token capture for router replay belongs in `incompatible_checks/algo.py`.

## Call from the entrypoint

Follow [run_grpo.py](../../../../examples/run_grpo.py). Pass the resolved dictionary to the shared validator. It runs support checks after schema and compatibility validation.

```python
from nemo_rl.config import EntryPoint, validate_config

config = validate_config(config, entrypoint=EntryPoint.GRPO, config_type=MasterConfig)
```

**Treat the validated config and its nested sections as read-only.** Checks must not change values, fill in defaults or normalize settings. Leave defaults and normalization to the schema or the code that prepares the config.

Select the entrypoint by the execution path. A tool that reuses the GRPO schema solely to verify refitting passes `EntryPoint.NONE` and still runs all common checks. Add an enum member in `config/interfaces.py` only for a distinct support path and handle it explicitly in both dispatchers. Unknown entrypoints raise `ValueError`.

Keep dispatch in [unsupported_checks/__init__.py](../../../../nemo_rl/config/validation/unsupported_checks/__init__.py). Run common checks first, then call the selected algorithm check. **Do not call these validators from backend setup or workers.** Keep training module imports used only for annotations under `TYPE_CHECKING` so importing validation stays lightweight.

## Choose where to add a check

**Identify the feature's owner first.** A feature implemented by only one entrypoint can still belong to a backend or configuration section. For example, SingleController is currently the only entrypoint that uses the generation router and fleet health probes. Keep their checks in `generation.py` and rollout failure and watchdog checks in `other.py`.

**Classify the feature as a whole before placing individual checks.** If the feature already belongs in `cross_section.py`, keep all its checks in the corresponding helper, including backend-specific and entrypoint-specific checks that read only one section. For example, keep SGLang validation sampling checks in `_check_validation_sampling`.

For a new feature, follow these steps in order and stop at the first match.

1. **Check whether the feature is intrinsic to an entrypoint or the entrypoint lacks the entire feature.** Group the related checks directly in that entrypoint's `check_*` function in `algo.py`, even when they span multiple configuration sections or apply to several algorithms within that entrypoint.
2. **Check whether the feature belongs to an existing backend or section.** Keep its checks in `policy.py`, `generation.py` or `other.py`, even if only one entrypoint lacks support or the check reads another section.
3. **Algorithms own their losses.** Keep checks for algorithm and loss features in `algo.py`. Never put a loss check in `cross_section.py`, even when it also reads policy, draft or distillation settings. Use the corresponding `check_*` for one entrypoint. Put shared checks directly in `check_common` and guard them with the entrypoints they apply to.
4. **Use `cross_section.py` only as a last resort.** Choose it only for a shared feature that spans multiple sections and has no single owner in steps 1–3. Group all checks for that feature in one private helper.

**When ownership is unclear, ask which checks you would remove together after implementing the missing functionality.** Prefer to group those checks together. The number of affected entrypoints alone cannot determine where a check belongs.

### Shared modules for step 2

| Shared feature | Where to put it |
| --- | --- |
| Training policy or backend | `policy.py`, in `check_policy` or a backend helper such as `_check_automodel` |
| Generation settings or backend | `generation.py`, in `check_generation` or the backend helper |
| Checkpointing, data, data plane or environment | `other.py`, in the section helper called by `check_other`. Split out a module when a section grows large. |

### Examples

**Example — loss normalization and filtering.** Keep `group_token_mean` and `loss_fn.seq_logprob_error_in_loss` in `algo.check_common` even though both check the training backend. Check normalization for GRPO, PPO and SingleController. Check in-loss filtering for GRPO and SingleController, including SingleController PPO.

**Example — SFT v2 validation.** SFT v2 lacks a validation loop. Adding that loop would let us lift the restrictions on validation scheduling, `data.validation` and `val:` checkpoint metrics together. Keep all three in `check_sft_v2`.

**Example — Energon packing.** Energon packing is part of the SFT v2 training path. Keep its dynamic batching and HybridEP checks in `check_sft_v2` under `# energon packing`, even though they read both `data` and `policy`.

**Examples — token capture and Forest.** Both features are specific to SingleController, even though they apply to both GRPO and PPO. Group their checks directly in `check_single_controller` under `# token capture` and `# forest`. Token capture limits GDPO and message-level advantage overrides. Forest adds restrictions on GRPO length penalties and on-policy distillation.

**Example — multiple dataloaders.** `data.use_multiple_dataloader` is a shared data feature. If SingleController adds support, remove its restriction and keep the async GRPO check in `_check_data` in `other.py`, even if async GRPO is the only remaining unsupported path.

**Example — Automodel pipeline parallelism (PP).** PP is a shared training backend feature, so keep its checks together in `_check_automodel` in `policy.py`. For `pipeline_parallel_size > 1`, use `entrypoint` and `path` to reject the `policy` block for DPO and MPO and only the `teacher` block for distillation. This leaves the distillation student unaffected.

**Example — draft refit.** The feature is transferring draft weights from training to generation. Support depends on both `policy.draft.enabled` and `policy.generation.refit_transport`, and neither backend alone owns the transfer. Keep this check in `_check_draft_refit` in `cross_section.py`. Automodel PP restrictions stay in `_check_automodel` even when they also read `refit_transport`.

**Example — validation sampling.** Support for validation sampling overrides depends on both the generation backend and the rollout environment. Keep the NeMo-Gym restrictions and the native SingleController exception together in `_check_validation_sampling` in `cross_section.py`.

### Reuse config getters

**When multiple checks read the same general-purpose section, reuse a getter from [config/utils.py](../../../../nemo_rl/config/utils.py)** such as `get_generation_config(config)` or `get_env_config(config)`. If no getter covers the shared lookup, add `get_<section>_config(config)` there so all callers resolve the section consistently.

`get_policy_configs(config)` yields the dotted path and block for policy, value, single or multiple teachers and the reward model environment. Apply the restriction only to the blocks it affects and use the actual path in suggestions.

## Organize the checks

**Add new checks directly to the existing algorithm, backend or section function in `algo.py`, `policy.py`, `generation.py` and `other.py`.** Do not create a separate helper for each feature in these modules.

**Do not add standalone utility functions to `incompatible_checks/` or `unsupported_checks/`.** Keep small calculations inline in the relevant check. Leave feature-specific helpers in the module that owns the feature, even when validation is their only caller.

Define helpers before callers. Within each function, use the following order and omit any step that does not apply.

1. `# resolve config` — Resolve only settings and derived values shared by multiple checks or helpers.
2. `# dispatch checks` — Call the relevant helpers.
3. Check the features handled directly by this function. Start each independent block with a short lowercase comment naming the feature or config key, without a final period. Separate blocks with a blank line.

**Keep setup used by only one check block directly under that block's comment.** For example, read and parse `fp4_cfg` in the block that checks FP4. Build the list of policy and OPD teacher Megatron settings immediately before the loop that checks them.

For example, [`check_generation`](../../../../nemo_rl/config/validation/unsupported_checks/generation.py) resolves the generation settings, dispatches Megatron checks when applicable, then checks `refit_transport` directly.

**When a function checks only one optional feature, return at the start if the feature is absent or disabled.** Put the guard before `# resolve config` when possible. Keep checks that require the feature to be enabled. If only one mode or subfeature is disabled, guard its checks with an `if` block so the other checks still run.

**Return early only before the first validation check.** A guard may follow `# resolve config` when it needs the resolved settings to decide whether the checks apply. For example, `_check_validation_sampling` can skip native SingleController validation after reading the backend and environment. Once validation begins, wrap conditional checks in `if` blocks so readers can see which checks run without tracking scattered returns.

Throughout `incompatible_checks/` and `unsupported_checks/`, keep `config` for the top-level argument. Omit `_config`, `_configs`, `_cfg` and `_cfgs` from local variables and helper parameters. Preserve getter names, types, config keys and user-facing paths. For example, write `automodel = policy.get("automodel_cfg")`.

**Use one private helper per feature in [unsupported_checks/cross_section.py](../../../../nemo_rl/config/validation/unsupported_checks/cross_section.py) and [incompatible_checks/cross_section.py](../../../../nemo_rl/config/validation/incompatible_checks/cross_section.py).**

- Keep `check_cross_section` limited to resolving shared sections and calling each helper exactly once, unconditionally, under `# dispatch checks`.
- Put all applicability checks inside the helper. Return early before validation if the entrypoint, transport or other settings make the feature inapplicable.
- Resolve only general-purpose sections such as `policy`, `generation`, `data` and `env` in `check_cross_section` and pass them to the helpers that use them.
- Pass `config` directly to helpers that need feature-specific or algorithm-specific settings. Read those settings inside the helper.
- If only one feature needs a config section, handle its absence at the start of that feature's helper so other checks still run.

```text
_check_feature_b(config, entrypoint):
    if entrypoint not in applicable_entrypoints or not feature_enabled(config):
        return

    validate_feature_b(config)

check_cross_section(config, entrypoint):
    # resolve config
    section_a = get_section_a(config)
    section_b = get_section_b(config)

    # dispatch checks
    _check_feature_a(section_a, section_b, entrypoint)
    _check_feature_b(config, entrypoint)
```

Use `raise_unsupported_feature` from `unsupported_checks/utils.py`. Name the feature, specify the condition when needed, and suggest a supported alternative or an exact config change. Include a relevant issue link in `tracking_url` when available.
