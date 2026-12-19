# Simplicity

Solve the whole problem with the least additional complexity.

- **Build only what the current task requires.** Check whether removing an unnecessary step solves the problem. Leave out config options, extension points and fallback paths that only serve hypothetical future requirements.
- **Use the first option that meets the requirements.** Start with [existing repository code and patterns](reuse-and-precedent.md), then try the standard library or platform features, then dependencies already available in the target environment. Write only the logic still missing.
- **Give each abstraction a concrete job.** Prefer a direct call over a wrapper that only forwards arguments. Keep a wrapper when it serves a purpose, such as isolating a backend behind the interface the driver expects.
- **Keep related steps together.** Keep a short operation in the function that owns it. Extract a helper when it makes the flow easier to read, enables reuse or isolates a distinct responsibility.
- **Check what the surrounding code already guarantees.** Before adding a guard, cast or cleanup step, check the schema, callers and resource lifetime. For example, if setup guarantees a value is an integer or `None` on every supported path, check only for `None` before comparing it.
- **Re-read the diff before finishing.** Remove redundant conversions, repeated checks and unrelated edits. Preserve readability, validation, error handling, numerical correctness, distributed behavior, compatibility and test coverage even when that takes more lines.
- **Make simplification suggestions actionable.** In review, identify what can be removed or replaced, show the simpler alternative and explain why it preserves the required behavior.
