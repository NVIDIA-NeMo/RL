# Incompatible config checks

## Decide what belongs here

Use [incompatible_checks](../../../../nemo_rl/config/validation/incompatible_checks/) when the validated `MasterConfig` and execution entrypoint are enough to identify conflicting settings or a missing prerequisite. Ask what the user must change to make the settings consistent.

- **Conflicting settings.** A training block must select exactly one of Megatron and Automodel. Report both backend flags and the affected block, such as `value` for a PPO critic.
- **Missing prerequisite.** Report a missing generation backend as `generation.backend` for Eval or `policy.generation.backend` for GRPO. For a missing backend block, name the required setting, such as `generation.vllm_cfg` for vLLM.
- **Unused settings.** Validation sampling overrides require a validation path that reads them. When validation is off, tell the user to match the training sampling values.

Keep types, individual field ranges and allowed names in the schema. Check conditions that need actual data, hardware or initialized objects at runtime. Use [unsupported feature checks](unsupported-feature-checks.md) for valid combinations that the selected implementation cannot run.

Split mixed cases by cause. For example, SingleController router replay with Megatron generation requires `token_capture.enabled`. That prerequisite belongs here. The restriction on Megatron-generation router replay outside SingleController belongs in `unsupported_checks/generation.py`.

**Check which backends implement a feature in `unsupported_checks/`.** For example, only vLLM and Megatron support Dynamo, so enforce that restriction in `unsupported_checks/generation.py`. A user who sets `dynamo_cfg` without enabling Dynamo has supplied an unused setting. Reject it in `incompatible_checks/generation.py`.

## Call from the entrypoint

Follow [run_grpo.py](../../../../examples/run_grpo.py). Pass the resolved dictionary to the shared validator. It builds the model and runs compatibility checks before feature support checks. Both checks receive the same model and entrypoint.

```python
from nemo_rl.config import EntryPoint, validate_config

config = validate_config(config, entrypoint=EntryPoint.GRPO, config_type=MasterConfig)
```

**Treat the model and its nested sections as read-only.** Never fill in a missing prerequisite, change a user setting or convert the model with `model_dump()`. Do not call these validators from backend setup or workers.

Keep dispatch in [incompatible_checks/__init__.py](../../../../nemo_rl/config/validation/incompatible_checks/__init__.py). Run common checks before the algorithm-specific check. `EntryPoint.NONE` runs only common checks. Handle new entrypoints in both dispatchers and keep the error for unknown entrypoints. Keep imports of algorithm types under `TYPE_CHECKING`.

## Choose where to add a check

**Identify the feature's owner first.** A feature implemented by only one entrypoint can still belong to a backend or configuration section. For example, SingleController is currently the only entrypoint that uses the generation router and fleet health probes. Keep their checks in `generation.py` and rollout failure and watchdog checks in `other.py`.

**Classify the feature as a whole before placing individual checks.** If the feature already belongs in `cross_section.py`, keep all its checks in the corresponding helper, including backend-specific and entrypoint-specific checks that read only one section. For example, keep SGLang validation sampling checks in `_check_validation_sampling`.

For a new feature, follow these steps in order and stop at the first match.

1. **Entrypoint-specific feature.** Use the corresponding `check_*` in `algo.py`, even if the feature spans sections. For example, keep SingleController token capture prerequisites in `check_single_controller`.
2. **Feature with a clear owner.** Group checks by the feature they constrain, even when the requirements differ by entrypoint. Use `policy.py` for training backends, `generation.py` for generation backends and `other.py` for sections such as checkpointing, data and the data plane.
3. **Algorithms own their losses.** Keep algorithm and loss checks in `algo.py`, even when they read multiple sections. Never put a loss check in `cross_section.py`. Use the corresponding `check_*` for one entrypoint. Put shared checks directly in `check_common` under the applicable entrypoints, as with in-loss filtering for GRPO and SingleController.
4. **Shared feature spanning sections with no single owner.** Use `cross_section.py` as a last resort. For example, validation sampling depends on the generation settings and the algorithm's validation schedule.

## Organize the checks

Reuse the [config getters](../../../../nemo_rl/config/utils.py). Iterate over `get_policy_configs(config)` for checks shared by training blocks and use the returned path in errors. Check prerequisites before reading dependent fields.

Follow the [shared check organization rules](unsupported-feature-checks.md#organize-the-checks) for naming, comments, block order and helper placement. In both validation modules, `check_cross_section` only resolves shared sections and calls each private feature helper once, unconditionally. Put entrypoint and feature guards at the start of each helper and return early when the check does not apply.

Use `# resolve config` only for settings and derived values shared by multiple checks or helpers. If only one check block needs a value, read or compute it directly under that block's comment.

Follow the shared rule for early returns. Separate independent checks with a blank line even when they share an outer condition.

Raise `ValueError` with the conflicting paths and values, the requirement and a concrete correction. For example, if both training backends are enabled, tell the user to disable one of the two flags on the affected block. Test the error through `check_incompatible_config` with the matching entrypoint.
