# Config validation

How to validate user configs loaded from YAML.

- **Do not hand-write type checks for user configs loaded from YAML; leave type validation to the existing config schema.** Contributing Details: [config-validation](details/config-validation.md).
- **Put checks for unsupported features and combinations in `nemo_rl/config/validation/unsupported_checks/`.** Use this package when the validated `MasterConfig` alone shows that the selected path cannot run an otherwise valid configuration. Contributing Details: [unsupported feature checks](details/unsupported-feature-checks.md).
- **Do not add new config-only checks for unsupported features or combinations outside `unsupported_checks/`.** We are gradually migrating existing checks from other parts of the codebase into this package.
