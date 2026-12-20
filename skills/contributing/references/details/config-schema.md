# Config schema

## Imports

Keep runtime imports at the top of each module under `nemo_rl/config/`. Put type-only imports in a top-level `TYPE_CHECKING` block. **The only exception for a local import is to avoid a circular import.**

The goal is to make `nemo_rl/config/` importable independently of the rest of NeMo RL. Keeping dependencies visible at the top makes it easier to identify what still needs to move or be removed.

Use only Python standard library imports in [constants.py](../../../../nemo_rl/config/constants.py) and [interfaces.py](../../../../nemo_rl/config/interfaces.py). Keep these two modules independent of each other and other project modules.

## Config utilities

Use [config/utils.py](../../../../nemo_rl/config/utils.py) for simple, shared config lookups, calculations and feature flags, such as `get_generation_config`, `get_grpo_batch_sizes` and `is_megatron_enabled`.

**Keep getters focused on reading a section.** Return `None` when an optional section is absent. Decide whether the section applies separately. Pass already resolved values to calculations so they do not repeat lookups or feature checks.

Keep complex conditions involving multiple sections, entrypoints or backends in the relevant validator or feature module. For example, `get_reward_model_config` reads `env.reward_model` even when the current run does not use it.
