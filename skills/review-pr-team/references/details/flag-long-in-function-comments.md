# flag-long-in-function-comments

> Every comment and docstring a PR adds stays at 1–2 lines (more than 5 is a finding, declarations and test docstrings included; Google-style `Args:`/`Returns:` sections do not count); in-function blocks of 3+ lines are the worst case: list each with a one-line replacement

Start with the comment blocks of 3+ lines that a PR adds **inside function bodies** (find each block's enclosing scope with `ast`; don't eyeball it). If there are many, raise one comment:
- anchor it on the worst block, with a suggestion that trims it;
- give the rule: keep a call-site comment only if it says what breaks when the line changes; design reasoning goes once in a docstring or docs; drop history and numbers nothing keeps true;
- list **every** in-function block with a concrete one-line replacement.

The same limit covers every comment and docstring a PR adds, declarations and test docstrings included: 1–2 lines is normal and more than 5 is too much. Google-style `Args:`/`Returns:` sections in a docstring do not count toward it; the summary above them does. A comment earns its place for a magic number, lines that must stay in sync with other code (link it), or a version pin. Also flag pointers to a PR this one waits on ("until Gym#N lands"); "see issue #N", "(#N)" explaining a cause, and user-facing "not supported yet" errors are fine. Scan added lines for `#\d{3,5}`, `Gym#`, `pull/`, "this PR" and "until … lands". The same limit applies to code inside our own suggestion blocks (#4894, #4968, #5098, #5410).

**Why:** The user, on PR #4052 (523 comment lines vs 1,769 code lines; one 33-line block inside a `with`): long mid-code comments are jarring, fill an agent's context ("if an agent can orient itself without the comment then we shouldn't add it"), and are re-edited in every later PR because they are wordy. Five were already wrong before merge. Cite those in the comment; they are the strongest evidence.
**How to apply:** run the block scan, classify by scope, cross-check each block against the other findings (a false comment is its own finding), and edit one comment rather than posting 20.
