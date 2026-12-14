# Unsupported feature checks

## Decide what belongs here

Use `nemo_rl/config/validation/unsupported_checks/` when a feature or combination is valid in principle but NeMo-RL has no implementation for the selected path. The final config must contain enough information to decide. For example, DPO cannot use dynamic batching.

- Use the schema for types, names and value ranges. Validate prerequisites, required inputs, metadata and shape or batch alignment where the schema or setup code defines them. Check conditions that depend on actual data, hardware or initialized objects at runtime.
- For a feature with both a support restriction and a prerequisite, check each in its own place. For example, `generation.py` checks that Megatron generation uses router replay only on SingleController. SingleController setup checks that token capture is enabled for router replay.

## Call from the entrypoint

After applying overrides, follow [run_grpo.py](../../../../examples/run_grpo.py). Pass the validated model directly so checks see the defaults and typed fields that training uses.

```python
check_outdated_config(config)
config = MasterConfig.model_validate(config)
check_unsupported_feature(config, entrypoint=EntryPoint.GRPO)
```

**Treat the validated config and its nested sections as read-only.** Checks must not change values, fill in defaults or normalize settings. Leave defaults and normalization to the schema or the code that prepares the config.

Import `EntryPoint` and `check_unsupported_feature` from `nemo_rl.config.validation`. Select the entrypoint by the execution path. A tool that reuses the GRPO schema solely to verify refitting passes `EntryPoint.NONE` and still runs all common checks. Add an enum member in `validation/interfaces.py` only for a distinct support path and handle it explicitly in the dispatcher. Unknown entrypoints raise `ValueError`.

Keep dispatch in [unsupported_checks/__init__.py](../../../../nemo_rl/config/validation/unsupported_checks/__init__.py). Run common checks first, then call the selected algorithm check. **Do not call these validators from backend setup or workers.** Keep training module imports used only for annotations under `TYPE_CHECKING` so importing validation stays lightweight.

## Choose the narrowest scope

| When the restriction applies | Where to put it |
| --- | --- |
| Only on a particular algorithm or execution path, even if it reads several sections | `algo.py`, in the corresponding function such as `check_grpo` or `check_single_controller` |
| Across training backends or within one backend | `policy.py`, in `check_policy` or a backend helper such as `_check_automodel` |
| To generation settings or a generation backend | `generation.py`, in `check_generation` or the backend helper |
| Across sections for multiple entrypoints | `cross_section.py`, with one private helper per feature |
| Within another shared section such as checkpointing, data, data plane or environment | `other.py`, in the section helper called by `check_other`. Split out a module when a section grows large. |

**When multiple checks read the same section, reuse a getter from [validation/utils.py](../../../../nemo_rl/config/validation/utils.py)** such as `get_generation_config(config)` or `get_env_config(config)`. If no getter covers the shared lookup, add `get_<section>_config(config)` there so all callers resolve the section consistently.

`get_train_backend_configs(config)` yields the dotted path and block for policy, value, single or multiple teachers and the reward model environment. Apply the restriction only to the blocks it affects and use the actual path in suggestions.

## Organize the checks

**Add new checks directly to the existing algorithm, backend or section function in `algo.py`, `policy.py`, `generation.py` and `other.py`.** Do not create a separate helper for each feature in these modules.

Define helpers before callers. Within each function, use the following order and omit any step that does not apply.

1. `# resolve config` — Read the settings the checks need into local variables.
2. `# dispatch checks` — Call the relevant helpers.
3. Check the features handled directly by this function. Start each independent block with a short lowercase comment naming the feature or config key, without a final period. Separate blocks with a blank line.

For example, [`check_generation`](../../../../nemo_rl/config/validation/unsupported_checks/generation.py) resolves the generation settings, dispatches Megatron checks when applicable, then checks `refit_transport` directly.

Throughout `unsupported_checks/`, keep `config` for the top-level argument. Omit `_config`, `_configs`, `_cfg` and `_cfgs` from local variables and helper parameters. Preserve getter names, types, config keys and user-facing paths. For example, write `automodel = policy.get("automodel_cfg")`.

**Only [cross_section.py](../../../../nemo_rl/config/validation/unsupported_checks/cross_section.py) requires a separate private helper for each new feature.** Keep checks for the same feature together in its helper. Resolve each section once in `check_cross_section` and pass each helper only the sections it needs. Keep early returns inside the helper so a missing generation section cannot skip unrelated checks.

```python
def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    # resolve config
    generation = get_generation_config(config)
    env = get_env_config(config)

    # dispatch checks
    _check_validation_sampling(generation, env, entrypoint=entrypoint)
```

Use `raise_unsupported_feature` from `unsupported_checks/utils.py`. Name the feature, specify the condition when needed, and suggest a supported alternative or an exact config change. Include a relevant issue link in `tracking_url` when available.
