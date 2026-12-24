# Config schema

## Imports

Keep runtime imports at the top of each module under `nemo_rl/config/`. Put type-only imports in a top-level `TYPE_CHECKING` block. **The only exception for a local import is to avoid a circular import.**

The goal is to make `nemo_rl/config/` importable independently of the rest of NeMo RL. Keeping dependencies visible at the top makes it easier to identify what still needs to move or be removed.

Use only Python standard library imports in [constants.py](../../../../nemo_rl/config/constants.py) and [interfaces.py](../../../../nemo_rl/config/interfaces.py). Keep these two modules independent of each other and other project modules.

## Config utilities

Use [config/utils.py](../../../../nemo_rl/config/utils.py) for simple, shared config lookups, calculations and feature flags, such as `get_generation_config`, `get_grpo_batch_sizes` and `is_megatron_enabled`.

**Getters should only check whether the requested section exists in the config.** Return the section if present or `None` if absent. Leave decisions about whether the section applies to the caller, even when they depend on the entrypoint, backend or other settings.

For example, `get_env_config(config)` returns `env` if present or `None` if absent. The caller checks `env.should_use_nemo_gym` to decide whether NeMo-Gym checks apply.

## Schema classes

Under `nemo_rl/config/schema/`, declare fields with their types, defaults and constraints. The only methods allowed on schema classes are read-only `@property` methods that derive values from those fields.

Keep all custom validation in [config/validation/](../../../../nemo_rl/config/validation/). Do not add `@field_validator`, `@model_validator` or validation logic inside properties.

Use field constraints for numeric ranges. Avoid adding separate infinity checks or dedicated tests for infinity on ordinary numeric fields.

## Algorithm schemas

Group related schemas under [config/schema/algo/](../../../../nemo_rl/config/schema/algo/). Keep each schema independent of the runtime code that consumes it.

- [loss.py](../../../../nemo_rl/config/schema/algo/loss.py) defines loss settings and normalization modes.
- [advantage.py](../../../../nemo_rl/config/schema/algo/advantage.py) defines advantage estimator settings, including GAE.
- [reward.py](../../../../nemo_rl/config/schema/algo/reward.py) defines reward shaping, scaling and penalties.

Keep loss functions, estimators, reward calculations and runtime data structures in their owning modules.

## Schema exports

Export public schemas from their category package and list them explicitly in `__all__`. For example, callers import `ClippedPGLossConfig` from `nemo_rl.config.schema.algo`. Within `nemo_rl/config/schema/`, import directly from the defining module to avoid circular imports.

Reserve `nemo_rl/config/schema/__init__.py` for entrypoint master configs. Keep section schemas such as `ClusterConfig` in their own category. Keep `nemo_rl/config/__init__.py` limited to `EntryPoint` and `validate_config`. When moving a schema, update callers and remove the old export.
