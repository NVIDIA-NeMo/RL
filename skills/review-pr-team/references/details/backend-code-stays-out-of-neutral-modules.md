# backend-code-stays-out-of-neutral-modules

> Backend-neutral modules (the GRPO loop, data plane, experience, packing, distributed, driver-side algorithms) neither name nor import a backend; flag every hit the PR adds, with the fix

**The loop.** `nemo_rl/algorithms/single_controller.py` is the GRPO loop: a train pump and a rollout pump. It should not know which rollout backend is in use. Flag any PR that adds code there (or to other neutral modules such as `nemo_rl/experience/rollout_recovery.py`) that names or parses a backend's concepts: Gym episodes, Gym rollout-id formats, participants, a coordinator, and the same for any other backend. Ask for it to move into the backend's package (`nemo_rl/environments/` for Gym), reached through a small backend-neutral interface the loop calls.

Also flag growth of the loop file itself. A feature that adds hundreds of lines to `single_controller.py` should live in one component the controller is handed and calls through a few named methods. The test: could someone turn the feature off, or swap Gym for another backend, without editing the loop?

**Imports.** Neutral code is every backend's shared path: `nemo_rl/data_plane/`, `nemo_rl/experience/`, `nemo_rl/data/packing/`, `nemo_rl/distributed/`, and the driver side of `nemo_rl/algorithms/`. Grep the PR's added lines there, including inside functions (a lazy import with "lazy so dense paths still work" is the usual tell, not an excuse), for:
- `megatron.` (core, rl, training, bridge)
- `nemo_automodel` / `automodel`
- `vllm`, `sglang`, `tensorrt_llm`, `transformer_engine`
- `nemo_rl.models.megatron`, `nemo_rl.models.generation.<engine>`, `nemo_rl.models.policy.workers`

Fix to suggest: move the backend-specific part behind the backend's own module (usually the worker), move the neutral logic into RL's neutral package, and if the worker needs a decision the driver made, send it with the batch (`meta.extra_info`, `meta.tags`) instead of importing the backend on the driver to recompute it.

Exceptions on main, so do not flag: `megatron.energon` in `nemo_rl/data/energon/` (a dataset library, not a training backend) and `nemo_rl/data/energon/sft_worker.py` (a Megatron-only subpackage). Flag only what the PR adds.

**Names.** When a generic class renames a backend-named key or field to a neutral one (`gym_restarted_episodes=` → `restarted_rollouts=`), that is the right direction, not a finding. Keep backend names only in the backend's own class and on saved-format or telemetry keys whose rename would break old checkpoints or dashboards.

**Why:** #4501 added `_summarize_gym_episodes` to `single_controller.py` and Gym rollout-id parsing to the generic recovery ledger; partial checkpointing added about 600 lines to the loop in #4500 alone. #4537 made `nemo_rl/data_plane/preshard.py` import `megatron.rl`, so the driver needed a Megatron install just to shard rows. On #5011 a staged comment asked to restore a Gym name in a generic log line and was deleted.
**How to apply:** in every review touching these modules, grep the added lines for backend names and imports. Treat each hit as a medium design finding: name the file it should move to and the interface method the loop would call. Report the net lines the PR adds to the loop file in the review body.
**Seen:** #4500, #4501, #5250 C7, #4537 C13/C19, #5011 C1
