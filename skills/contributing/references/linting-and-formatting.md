# Linting and formatting

Code style for the Python and shell a change writes.

- **Follow the code style for every Python and shell line you write.** It covers the Google style guides, `uv run`, the Python version, indentation, naming, comments and docstrings, keyword-only arguments, reflection, type annotations and imports. Contributing Details: [linting-and-formatting](details/linting-and-formatting.md).
- ★ **Name a new concept (class, named step, boundary field, mode or module) for what it holds, in words the domain already uses; vague nouns (`plan`, `info`, `manager`) and made-up compounds need a rename.** `request_replay` held message hashes, so it is being renamed to `request_message_hashes` (issue #5123); `Meta`/`Metadata` is for objects that point at data elsewhere, not ones holding tensors (#4537). Local variables, parameters and private helpers are out of scope. Review Details: [name-concepts-for-what-they-hold](../../review-pr-team/references/details/name-concepts-for-what-they-hold.md).
