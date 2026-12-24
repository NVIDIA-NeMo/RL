# Config validation

How to validate user configs loaded from YAML.

- **Call `validate_config` from `nemo_rl.config` once per entrypoint on the resolved dictionary.** Pass the execution path as `entrypoint` and the schema as `config_type`. Use the returned model. The shared validator applies overrides in place, checks for outdated settings except on Eval, builds the model, then checks compatibility and feature support.
- **Put overrides determined by the config and entrypoint in `nemo_rl/config/validation/config_overrides.py`.** Group overrides by feature or backend and call each function once from `apply_config_overrides`. Never define field defaults here. Define them on `BaseModel` fields or in the exemplar YAML for `TypedDict` fields. Contributing Details: [config overrides](details/config-overrides.md).
- **Do not repeat or reimplement checks from `nemo_rl/config/validation/` elsewhere.**
- **When you remove or rename a previously supported config key, or change the shape it accepts, add a check to `nemo_rl/config/validation/outdated_checks.py` so a stale user config fails at startup with the migration to apply.** A spelling or shape introduced and replaced within the same PR needs no migration check or dedicated migration tests; verify its history against the PR base first (#5037). Contributing Details: [removing-outdated-config](details/removing-outdated-config.md).
- **Do not hand-write type checks for user configs loaded from YAML; leave type validation to the existing config schema.** Contributing Details: [config-validation](details/config-validation.md).
- **Put config-only checks for conflicting settings and missing prerequisites in `nemo_rl/config/validation/incompatible_checks/`.** Run them on the validated `MasterConfig` before checking feature support. Contributing Details: [incompatible config checks](details/incompatible-config-checks.md).
- **Put checks for unsupported features and combinations in `nemo_rl/config/validation/unsupported_checks/`.** Use this package when the validated `MasterConfig` alone shows that the selected path cannot run an otherwise valid configuration. Contributing Details: [unsupported feature checks](details/unsupported-feature-checks.md).
- **Do not add new compatibility or feature support checks based solely on config outside their respective packages.** We are gradually centralizing existing checks.
