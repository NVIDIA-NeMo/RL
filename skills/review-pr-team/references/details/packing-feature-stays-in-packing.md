# packing-feature-stays-in-packing

> A change to how rows are grouped into forwards or split across DP ranks is a packing feature and should touch only packing

**Trigger:** the PR changes how rows are grouped into forwards or split across DP ranks: a new sequence-packing variant, shared-prefix packing, dynamic batching, a new bin packer. Shared-prefix execution (store each prompt once, run the completions as branches after it) is a packing feature, whatever its config block or modules are called.

Expected footprint:
- **config:** one option under `policy.sequence_packing` (or `dynamic_batching`), with any backend check at setup;
- **driver:** `shard_meta_for_dp` / preshard, which decides how rows split across ranks; it must not import Megatron or `megatron.rl`, even lazily;
- **driver → worker:** the decision travels in `KVBatchMeta.extra_info`, beside `MICRO_BATCH_INDICES` and `GLOBAL_FORWARD_PAD_SEQLEN`; per-row facts go in `meta.tags`;
- **worker:** the backend's microbatch iterator and forward.

Flag anything outside that footprint as a low-severity design finding, with the packing-side alternative: a new top-level config block; train-loop changes (`single_controller.py` chunk rounding, a `group_multiple` argument to the sampler); a new argument on the generic fetch mixin (`TQWorkerMixin`); setup checks against unrelated features (samplers, streaming, drop budgets). These usually mean the packing imposed a rule (for example, "equal whole groups per rank") that other layers had to work around. Ask whether the rule is needed: main's packer already gives ranks unequal row counts and only equalizes forwards.

**Why:** #4537 spread shared-prefix packing over 18 files: a 14-key top-level config block, 80 lines in the train loop, a `stage` argument on every fetch, and five setup checks for unrelated features. Most of it existed because the packing required equal whole groups per DP rank, which Megatron does not need. The review asked for one `sequence_packing` key, a flag in `meta.extra_info` instead of `stage`, and no train-loop changes.
**How to apply:** list every file the PR touches outside the footprint. For each, ask what packing rule forced it and whether the decision could travel in `meta.extra_info`. Raise the set as one design comment, or fold it into the config comment.
**Seen:** #4537 C19, C22
