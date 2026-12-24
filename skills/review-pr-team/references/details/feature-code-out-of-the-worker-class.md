# feature-code-out-of-the-worker-class

> A feature with its own logic belongs in its own module, not spread across a policy worker or actor class; the worker calls it in 2–10 lines

`MegatronPolicyWorker` and its siblings implement the policy interface, so a reader should see that interface, not one feature's internals. When a PR adds a feature to a worker or actor class, size it:

- **A small knob** (a value that changes how something is normalized, or which branch runs): a few lines in the worker are fine.
- **A feature with its own logic** (planning, validation, reordering, collectives): its own module, such as `nemo_rl/models/<backend>/<feature>/`, with the worker calling 2–10 lines of functions. This holds however large the feature is.
- **Pure helpers** are plain functions in that module, not `_private` methods on the worker.
- **A stateful piece** (a watchdog, a supervisor, anything that keeps state across steps) is its own object, built at `__init__` and held by the worker. `SingleControllerActor` already follows this with `EngineSupervisor`, `RolloutSnapshotter`/`RolloutRestorer`, `DataPlaneCheckpointBarrier` and `TQTeacherLogprobCoordinator`.
- **Validation** lives once, in the feature's config module, not re-checked inside the worker.

The same applies to shared files: code that only one backend or model family uses goes in a module under that backend's package, and `nemo_rl/models/policy/__init__.py`, `sft_v2.py` and general setup files keep one validate call and one hook call. A driver-imported module holds plain data with no top-level backend imports, as `nemo_rl/models/megatron/mimo.py` does.

**Trigger:** the diff adds more than about 50 lines, or more than two new methods, for one feature to a policy worker, a generation worker or the single-controller actor; or more than a small call to a shared file for one backend or model.

**Why:** On #4537 shared-prefix packing added 444 lines of new methods to `MegatronPolicyWorker` (planning, a forward-count all-reduce, a row-order restore, two config re-checks, three helpers). The review asked to move them into `nemo_rl/models/megatron/shared_prefix/`, leaving about three calls in the worker. On another review a single-model feature added over 100 lines each to `policy/__init__.py`, `sft_v2.py` and `megatron/setup.py`.
**How to apply:** count the lines and new methods each feature adds to worker, actor and shared files. Over the trigger, raise one structure comment with a table (each method, what it does, where it goes, or "delete" when it repeats a check), a 3–5 line sketch of the calls that stay, and the composable-object precedent for anything stateful. Pair it with the config-location ask when it is the same feature.
**Seen:** #4537 C26
