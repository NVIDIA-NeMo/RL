# Config overrides

Use [config_overrides.py](../../../../nemo_rl/config/validation/config_overrides.py) for settings derived from other config values or the entrypoint. For example, a dataset can inherit settings from `data.default` when it omits those settings. The override reads the values from `data.default`.

**Never define field defaults in an override function.** Define [defaults](config-conventions.md#where-defaults-live) on `BaseModel` fields or in the exemplar YAML for `TypedDict` fields. Resolve values that depend on actual data, hardware or initialized objects at runtime.

## Add an override

1. Group overrides for the same feature or backend in one `apply_<feature>_overrides` function above `apply_config_overrides`. Label each block with a short lowercase comment. Update the resolved dictionary in place and return `None`.
2. Call the function once from `apply_config_overrides`. Keep the dispatcher limited to calls. Pass `entrypoint` only when needed and check applicability inside the function. If an override reads values set by another override, call it after that override. For example, NeMo-Gym enables HTTP before vLLM resolves tokenizer initialization, and vLLM updates video settings before datasets inherit `data.default`.
3. Leave outdated keys visible to migration checks and report conflicting settings through [compatibility checks](incompatible-config-checks.md).
4. Use the resulting settings directly in setup and workers. Do not repeat the override there or mutate the config during validation checks.
