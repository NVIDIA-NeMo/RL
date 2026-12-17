# Incompatible config checks

## Decide what belongs here

Use [incompatible_checks](../../../../nemo_rl/config/validation/incompatible_checks/) when the validated `MasterConfig` and execution entrypoint are enough to identify conflicting settings or a missing prerequisite. Ask what the user must change to make the settings consistent.

- **Conflicting settings.** A training block must select exactly one of Megatron and Automodel. Report both backend flags and the affected block, such as `value` for a PPO critic.
- **Missing prerequisite.** Selecting vLLM requires a `vllm_cfg` block. Report the actual path, such as `generation.vllm_cfg` for Eval or `policy.generation.vllm_cfg` for GRPO.
- **Unused settings.** Validation sampling overrides require a validation path that reads them. When validation is off, tell the user to match the training sampling values.

Keep types, individual field ranges and allowed names in the schema. Check conditions that need actual data, hardware or initialized objects at runtime. Use [unsupported feature checks](unsupported-feature-checks.md) for valid combinations that the selected implementation cannot run.

Split mixed cases by cause. For example, SingleController router replay requires `token_capture.enabled`. That prerequisite belongs here. The restriction on Megatron-generation router replay outside SingleController belongs in `unsupported_checks/generation.py`.

## Call from the entrypoint

Follow [run_grpo.py](../../../../examples/run_grpo.py). Pass the resolved dictionary to the shared validator. It builds the model and runs compatibility checks before feature support checks. Both checks receive the same model and entrypoint.

```python
from nemo_rl.config import EntryPoint, validate_config

config = validate_config(config, entrypoint=EntryPoint.GRPO, config_type=MasterConfig)
```

**Treat the model and its nested sections as read-only.** Never fill in a missing prerequisite, change a user setting or convert the model with `model_dump()`. Do not call these validators from backend setup or workers.

Keep dispatch in [incompatible_checks/__init__.py](../../../../nemo_rl/config/validation/incompatible_checks/__init__.py). Run common checks before the algorithm-specific check. `EntryPoint.NONE` runs only common checks. Handle new entrypoints in both dispatchers and keep the error for unknown entrypoints. Keep imports of algorithm types under `TYPE_CHECKING`.

## Choose where to add a check

Follow these steps in order and stop at the first match.

1. **Entrypoint-specific feature.** Use the corresponding `check_*` in `algo.py`, even if the feature spans sections. For example, keep SingleController token capture prerequisites in `check_single_controller`.
2. **Shared feature with a clear owner.** Group checks by the feature they constrain, even when the requirements differ by entrypoint. Use `policy.py` for training backends, `generation.py` for generation backends and `other.py` for sections such as checkpointing, data and the data plane.
3. **Algorithm-specific restriction.** Use the algorithm's `check_*` in `algo.py`. This includes checks that read only `loss_fn`.
4. **Shared feature spanning sections with no single owner.** Use `cross_section.py` as a last resort. For example, validation sampling depends on the generation settings and the algorithm's validation schedule.

## Organize the checks

Reuse the [config getters](../../../../nemo_rl/config/utils.py). Iterate over `get_policy_configs(config)` for checks shared by training blocks and use the returned path in errors. Check prerequisites before reading dependent fields.

Keep `config` for the top-level model. Use names like `policy`, `generation` and `megatron` for local variables and helper parameters. Omit the suffixes `_config`, `_configs`, `_cfg` and `_cfgs`. Preserve getter names, schema fields and user-facing paths.

Place early exits before `# resolve config`. Then use the following order, omitting empty steps.

1. `# resolve config` reads the settings needed at this level.
2. `# dispatch checks` calls the relevant helpers.
3. Give each independent check a short lowercase comment naming the feature or key, without a final period. Separate checks with a blank line, including inside shared conditions.

In `algo.py`, `policy.py`, `generation.py` and `other.py`, add checks directly to the existing algorithm, backend or section function. **Only `cross_section.py` uses one private helper per feature.** Define helpers before callers. Resolve shared sections once in `check_cross_section`. Pass the full model when a helper needs feature-specific settings and read them inside that helper. Keep feature-specific early exits inside the helper so unrelated checks still run.

```text
check_cross_section(config, entrypoint):
    # resolve config
    section = get_section_config(config)

    # dispatch checks
    _check_feature_a(config, section, entrypoint)
    _check_feature_b(section)
```

Raise `ValueError` with the conflicting paths and values, the requirement and a concrete correction. For example, if both training backends are enabled, tell the user to disable one of the two flags on the affected block. Test the error through `check_incompatible_config` with the matching entrypoint.
