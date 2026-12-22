# Config schema

## Imports

Keep runtime imports at the top of each module under `nemo_rl/config/`. Put type-only imports in a top-level `TYPE_CHECKING` block. **The only exception for a local import is to avoid a circular import.**

The goal is to make `nemo_rl/config/` importable independently of the rest of NeMo RL. Keeping dependencies visible at the top makes it easier to identify what still needs to move or be removed.

Use only Python standard library imports in [constants.py](../../../../nemo_rl/config/constants.py) and [interfaces.py](../../../../nemo_rl/config/interfaces.py). Keep these two modules independent of each other and other project modules.

## Config utilities

Use [config/utils.py](../../../../nemo_rl/config/utils.py) for simple, shared config lookups, calculations and feature flags, such as `get_generation_config`, `get_grpo_batch_sizes` and `is_megatron_enabled`.

**Getters should only check whether the requested section exists in the config.** Return the section if present or `None` if absent. Leave decisions about whether the section applies to the caller, even when they depend on the entrypoint, backend or other settings.

For example, `get_env_config(config)` returns `env` if present or `None` if absent. The caller checks `env.should_use_nemo_gym` to decide whether NeMo-Gym checks apply.
