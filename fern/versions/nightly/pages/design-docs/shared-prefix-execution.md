---
title: "Shared-prefix execution for GRPO (experimental)"
---
GRPO generates several completions for each prompt. With ordinary sequence packing, every row of a microbatch stores its own copy of the prompt, so the policy runs the prompt again for every completion when it computes log probabilities and when it trains. Shared-prefix execution is a mode of the sequence packer that stores a prompt once per microbatch for the rows that start with it.

The option is `policy.sequence_packing.share_prefixes`, and it is off unless it is set to `true`. It targets single-controller GRPO with a text-only hybrid model on the Megatron backend. A hybrid model is a model that Megatron Bridge builds through `HybridModelProvider`. The option does not change the GRPO objective, the sampled completions or rollout generation.

A microbatch that shares a prompt is an ordinary packed microbatch with three more fields on Megatron-LM's `PackedSeqParams`. The existing packer, the existing microbatch code and the existing loss code run it.

## Terms

- A *row* is one training sequence: a prompt followed by the tokens after it.
- A *microbatch* is the set of rows of one model forward. The packer calls it a bin.
- The *prompt* of a row is its leading tokens that carry no loss, as the rollout reassembler records them.
- A *holder row* is the first row of a microbatch with a given prompt. It stores its prompt whole.
- A *dependent row* is a later row of the same microbatch with the same prompt, when the prompt is longer than the halo. It stores the last `halo` tokens of the prompt and then its own tokens.
- The *head* of a dependent row is the leading prompt tokens that it does not store. It reads them from its holder row.
- The *halo* is the number of prompt tokens that a dependent row stores. It is the number of multi-token prediction (MTP) layers plus one.
- The *held count* of a row is the length of its head: 0 for a holder row, and the prompt length minus the halo for a dependent row.
- The *stored length* of a row is its length minus its held count.
- The *padding multiple* is `policy.make_sequence_length_divisible_by`. Every stored row is padded to a multiple of it.

Head, halo and dependent are Megatron-LM's terms. The table maps the other terms to Megatron-LM's names.

| Term on this page | In Megatron-LM |
|---|---|
| Microbatch | Pack |
| Row | Segment |
| Holder row | Independent segment: `seq_prefix` is -1 |
| Dependent row | Dependent segment: `seq_prefix` is the index of its holder row |
| Held count | `seq_prefix_len` |
| Halo | `seq_prefix_halo` |

Example: two rows with the same prompt of 10 tokens, completions `A` and `B`, and no MTP layers, so the halo is 1.

| Row | Role | Held count | Stored tokens | `seq_prefix` | `seq_prefix_len` |
|---|---|---|---|---|---|
| 0 | Holder row | 0 | Prompt tokens 0 to 9, then `A` | -1 | 0 |
| 1 | Dependent row | 9 | Prompt token 9, then `B` | 0 | 9 |

Row 1 reads prompt tokens 0 to 8 from row 0. With one MTP layer the halo is 2: row 1 then stores prompt tokens 8 and 9, and its held count is 8.

Sharing a prompt is unrelated to forest training (`token_capture.forest.enabled`), in which one rollout can own several rows. [Forest training](#forest-training) says how the two combine.

## Configuration

Add one key to the sequence-packing block of a single-controller GRPO recipe for a text-only hybrid model. The fragment shows the key next to the settings it depends on. The token budgets are illustrative.

```yaml
policy:
  sequence_packing:
    enabled: true
    algorithm: modified_first_fit_decreasing  # required key; a dispatch that shares prompts does not use it
    train_mb_tokens: 32768
    logprob_mb_tokens: 32768
    share_prefixes: true
  make_sequence_length_divisible_by: 16  # a multiple of 2 * TP * CP
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 2
    context_parallel_size: 4
    sequence_parallel: true
data_plane:
  enabled: true
token_capture:
  enabled: true
```

Run the recipe with the single-controller launcher:

```sh
uv run examples/run_single_controller.py --config <recipe>.yaml
```

`examples/configs/recipes/llm/grpo-nano-v2-12b-1n8g-megatron-single-controller-token_capture-shared-prefix.yaml` is a complete recipe.

The same launcher runs single-controller PPO. A single-controller PPO run goes through the same checks, and its policy packs as a GRPO policy does. No test runs PPO with the option on.

On-policy distillation teachers and the inference-only policy of non-colocated Megatron generation copy the policy config. They set the key to `false` in their copy, so they pack without sharing. A value model also packs without sharing.

## How it works

The rollout reassembler tags every row. The driver packs the rows of every data-parallel rank from those tags and sends one integer per row to the worker. Each Megatron worker shifts its rows by that integer and sets the three fields. The table lists where each part lives.

| File | Role |
|---|---|
| `nemo_rl/data_plane/schema.py` | The names of the two row tags (`PROMPT_LENGTH_TAG`, `PROMPT_DIGEST_TAG`) and of the batch column of held counts (`SHARED_PREFIX`). |
| `nemo_rl/experience/rollout_reassembler.py` | Writes the two tags on every row. |
| `nemo_rl/algorithms/forest_utils/utils.py` | `pad_forest_step_rows` gives an execution-padding row prompt length 0. |
| `nemo_rl/models/policy/lm_policy.py` | `Policy.__init__` puts the halo into the sequence-packing arguments. |
| `nemo_rl/data_plane/preshard.py` | `shard_meta_for_dp` copies the tags into the batch it packs, and ships the held counts to each rank. It logs how many rows of a dispatch reuse the prompt of another row and how many tokens they skip. |
| `nemo_rl/distributed/batched_data_dict.py` | `shard_by_batch_size` calls the packer mode. `SequencePackingArgs` has the key `shared_prefix_halo`. |
| `nemo_rl/data/packing/algorithms.py` | `SequencePacker.pack_shared_prefixes`, the packer mode. |
| `nemo_rl/data_plane/worker_mixin.py` | Turns the held counts into a batch column. Puts the per-token outputs that the loss returns in training (`curr_logprobs`) back at the row's own columns. |
| `nemo_rl/models/megatron/data.py` | The microbatch iterator checks and shifts the rows and sets the fields. `shift_rows` shifts a tensor row by row. |
| `nemo_rl/models/megatron/train.py` | `LogprobsPostProcessor` shifts the log probabilities back. |
| `nemo_rl/config/validation/unsupported_checks/algo.py` | The startup rules of the option: the blocks `# share prefixes` and `# share prefixes on the value model` of `check_single_controller`, and one refusal each in `check_grpo` and `check_ppo`. |
| `nemo_rl/models/policy/shared_prefix.py` | `validate_shared_prefix_config`, the check of the prerequisites, and `validate_shared_prefix_model`, the worker setup check. |

Code under `nemo_rl/` sets fields of `PackedSeqParams` and imports no shared-prefix module of Megatron-LM. The packer, `shard_meta_for_dp` and the config checks import no Megatron-LM module, so the driver packs without a Megatron-LM install.

### 1. The rollout reassembler tags every row

The rollout reassembler writes two tags on every row it publishes. `PROMPT_LENGTH_TAG` (`prompt_length`) is the number of prompt tokens at the start of the row. `PROMPT_DIGEST_TAG` (`prompt_digest`) is a 56-bit BLAKE2b digest of those tokens. The reassembler writes the tags whether or not the option is on. The tags are row metadata (`KVBatchMeta.tags`), not data-plane columns.

The prompt length is 0 for a row that is not valid and for a row whose `token_mask` is nonzero inside its prompt. Such a row gets the digest of the empty prompt and never shares.

### 2. The driver packs each global batch

When the option is on, `Policy.__init__` adds `shared_prefix_halo` to the sequence-packing arguments. Its value is `(policy.megatron_cfg.mtp_num_layers or 0) + 1`.

`shard_meta_for_dp` copies the two tags into the batch it packs when every row of the dispatch carries the digest tag. It does this whether or not the option is on. `shard_by_batch_size` then calls `SequencePacker.pack_shared_prefixes` in place of `pack` when the arguments carry the halo and the batch carries the digest. It calls the method once per global batch, as it calls `pack`. In every other case it packs as it does without the option.

Two rows have the same prompt when they have the same prompt length and the same digest. `pack_shared_prefixes` works as follows:

- It sorts the rows by prompt length and digest, so rows with the same prompt are adjacent.
- It packs next-fit: it fills one bin at a time, in that order.
- The first row of a prompt in a bin costs its whole length. A later row with the same prompt costs its stored length. Both are padded to the padding multiple.
- A row that does not fit the open bin, or that finds `max_sequences_per_bin` rows in it, opens a new bin and costs its whole length there.
- It brings the number of bins to a multiple of the number of data-parallel ranks with the method that `pack` uses, which moves single rows to new bins.
- It then sets the held counts. In each bin, the first row of each prompt gets 0. Every later row with the same prompt gets its prompt length minus the halo. A prompt that is not longer than the halo gives 0.

The method returns the bins and the held count of every row. It holds no tokens: the driver matches prompts by length and digest only.

### 3. One integer per row reaches the worker

`shard_by_batch_size` stores the held counts in the batch column `SHARED_PREFIX` (`shared_prefix`). `shard_meta_for_dp` ships them to each rank as a list in `extra_info["shared_prefix"]`, in the order of the rank's `sample_ids`. The list travels next to the three entries that ordinary packing ships: `MICRO_BATCH_INDICES`, `MICRO_BATCH_LENGTHS` and `ELEM_COUNTS_PER_GB`. `MICRO_BATCH_LENGTHS` holds sums of stored padded lengths.

For every dispatch that carries the halo, `shard_meta_for_dp` logs one line at INFO on the logger `nemo_rl.data_plane.preshard`: how many rows reuse the prompt of another row and how many tokens they skip, each next to the total of the dispatch. A dispatch that shares nothing logs 0 for both, also when a row lacks the digest tag.

The worker fetches its rows through the same path as in ordinary packing. `TQWorkerMixin` then turns the list into the batch column, and the column travels with every microbatch slice.

### 4. The worker shifts the rows and sets the fields

`make_processed_microbatch_iterator` handles each microbatch in this order:

1. If no row of the microbatch has a positive held count, the iterator drops the column. The microbatch is then an ordinary pack: the iterator does not check or shift its rows, and it sets no field.
2. If the model packs its own sequences, the iterator raises `NotImplementedError`.
3. `_check_shared_prefix_rows` checks each dependent row against its holder row, which is the nearest earlier row with held count 0. A dependent row must have such a row before it. The first `held` tokens of the dependent row must equal those of the holder row. The `token_mask` of the dependent row must be 0 on its first `held + halo` tokens, which are its whole prompt. When the microbatch carries `router_excluded_rows`, neither a dependent row nor its holder row may have the flag. A row that breaks one of these rules raises `ValueError`.
4. Every tensor of the microbatch with the first two dimensions of `input_ids` is shifted left by the held count of its row, and the row lengths shrink by it. `shift_rows` fills the vacated columns with zeros.
5. `process_microbatch` packs the shifted rows as it packs any rows. Each stored row is padded to the padding multiple.
6. The iterator sets the fields below on the `PackedSeqParams` of the microbatch with `dataclasses.replace`.

| Field | Value |
|---|---|
| `seq_prefix_len` | The held count of each row. |
| `seq_prefix` | For a dependent row, the index of its holder row. -1 for every other row. |
| `seq_prefix_halo` | The halo. |
| `max_seqlen_q`, `max_seqlen_kv` | The largest sum of a row's held count and the length of its slot, which is the stored row and the padding after it. Rotary positions run that far. |
| `total_tokens` | The length of the whole pack, over all context-parallel ranks. |

The check of step 3 runs in the worker because the driver holds no tokens. The driver pairs rows by prompt length and digest, and the worker pairs them by position. The check therefore also fails when the rows of the worker are not in the driver's order and a dependent row then follows a row with other tokens.

The mask check covers the halo for this reason. A dependent row gets no next-token prediction for its first stored token. With MTP depth `d`, it gets no depth-`k` prediction for its first `k + 1` stored tokens, for every `k` up to `d`. Each halo token therefore lacks a prediction at some depth. A token with loss there would be left out of the loss and still be counted in the loss normalizer, which is counted before the shift.

NeMo-RL writes the padded boundaries into `cu_seqlens_q`, as it does for any pack, so a segment spans its stored row and the padding after it. When the model has MTP layers, the position ids of a row start at its held count.

In the forward, a dependent row attends to its head in the holder row and then to its own tokens. Megatron-LM reads the three fields through `get_shared_prefix_plan` in [`megatron/core/shared_prefix/plan.py`](https://github.com/NVIDIA/Megatron-LM/blob/72f55ba4a9ef9a2c51d98cda1f400a8d3c356989/megatron/core/shared_prefix/plan.py).

### 5. Log probabilities are shifted back and the loss runs as before

`LogprobsPostProcessor` computes the log probabilities of the stored rows and prepends one zero to each row, as for any rows. For a microbatch with the column it then shifts each row right by its held count, back to the row's own columns.

A dependent row therefore returns 0 at columns 0 to `held` inclusive. The columns below `held` are filled with zeros. Column `held` holds the prepended zero. From column `held + 1` on, the row returns the log probabilities of its own tokens. All columns up to `held` lie inside the prompt, which carries no loss.

The loss code has no change. It runs on the stored rows, with the mask, the advantages and the other per-token inputs of each row shifted with the row.

The log-probability pass, the reference-policy pass and training use the same microbatch iterator, so the same code runs in all three.

## Token budget and the halo

Each microbatch is limited by the token budget of its pass, as in ordinary packing: `logprob_mb_tokens` for a log-probability pass and `train_mb_tokens` for training.

- A row counts at its stored length, padded to the padding multiple. A holder row counts whole. A dependent row counts its halo and its own tokens.
- This holds in every pass, with and without MTP layers.
- Each pass is packed on its own, with its own budget. A row can be a holder row in one pass and a dependent row in another.

The halo is the number of MTP layers plus one, because an MTP layer of depth `k` predicts `k + 1` tokens ahead from the row's own tokens.

- The driver and the worker both compute the halo from `policy.megatron_cfg.mtp_num_layers` in the policy config. An absent key counts as 0.
- The key is optional, and the checkpoint decides the number of MTP layers of the model when the key is absent. Worker setup therefore compares the config value with the built model (see [Requirements](#requirements)).
- The halo is the same in the log-probability pass and in training.
- A row whose prompt is not longer than the halo stores its prompt whole.

## Data parallel and context parallel

Data parallel size above 1:

- The packer is built with the number of ranks as its minimum bin count and as its bin-count multiple, as in ordinary packing. Every rank therefore runs the same number of microbatches per global batch.
- Bins go to ranks round-robin, as in ordinary packing. `microbatch_order` then orders the bins of each rank, as in ordinary packing.
- The held counts are set after the number of bins is adjusted. A row moved to a new bin stores its prompt whole there.
- When the rows of one prompt do not fit one bin, each bin gets its own holder row. No state crosses microbatches or ranks.
- A global batch whose row count is not a multiple of the number of ranks raises, as in ordinary packing.
- The worker decides per microbatch whether it sets the fields. At the same index, one rank can run a microbatch with the fields while another rank runs an ordinary pack. NeMo-RL runs the same collectives for both.

Context parallel size above 1:

- Each stored row is padded to the padding multiple and split across the context-parallel ranks, as in ordinary packing.
- The packing code sets `total_tokens` to the tokens of one context-parallel rank. Megatron-LM's plan needs the length of the whole pack, so the iterator sets `total_tokens` to the last padded boundary.
- The three fields and the boundaries describe the whole pack. They are equal on every context-parallel rank.

## Requirements

The launcher:

- The single-controller launcher, `examples/run_single_controller.py`. It requires `data_plane.enabled: true` for every run.
- The startup check of the legacy GRPO launchers (`check_grpo`, which `check_unsupported_feature` runs) rejects the key, because these launchers shard rows without the two tags. They are `examples/run_grpo.py`, `examples/run_vlm_grpo.py`, `examples/run_grpo_sliding_puzzle.py` and `examples/nemo_gym/run_grpo_nemo_gym.py`.
- The startup check of the legacy PPO launcher (`check_ppo`) rejects the key for the same reason. The launcher is `examples/run_ppo.py`.
- Launchers of other algorithms run no check of the key, and their rows carry no tags. On the Megatron backend, each policy worker of such a run still runs `validate_shared_prefix_model` at setup when the key is `true`. That check raises for a model that fails one of its rules. A run whose model passes packs without sharing, and it prints no message.

Two checks of the single-controller launcher hold the rules of the option. Both run on the driver, before any worker starts. `check_unsupported_feature` runs first of the two. Its block `# share prefixes` in `check_single_controller` rejects the settings that the option does not support, in one error that names every such setting. The block before it rejects `value.sequence_packing.share_prefixes` in an error of its own, with the policy's option on or off. `validate_single_controller_config` then calls `validate_shared_prefix_config`, which rejects a config that lacks a prerequisite: sequence packing, the Megatron backend or token capture. The first table lists the rules with a reason in the code of NeMo-RL or of Megatron-LM. Its first three rows are the prerequisites.

| Required setting | Reason |
|---|---|
| `policy.sequence_packing.enabled: true` | The option is a mode of the packer. Without packing nothing reads it. |
| `policy.megatron_cfg.enabled: true` | Only the Megatron microbatch code reads the held counts. |
| `token_capture.enabled: true` | Only the rollout reassembler writes the two tags. |
| `policy.is_vlm: false` | The digest covers token ids only, and media inputs are not shifted with a row. |
| `policy.router_replay.enabled: false` | The shift drops the recorded routes of a dependent row for its head. Nothing compares them with the routes of the holder row. |
| `on_policy_distillation.full.enabled: false` | The teacher payload columns are not shifted with the tokens of a row. |
| `policy.megatron_cfg.zero_train_gen_mismatch: false` | That option needs every row to start on a Mamba chunk boundary of its request. A dependent row starts inside its prompt. |
| `policy.megatron_cfg.use_fused_linear_logprobs: false` | The fused forward rolls labels over the whole packed row. The option has no rule of its own for this setting: `check_unsupported_feature` already rejects it with sequence packing, which the option requires. |
| `policy.megatron_cfg.batch_invariant_mode: false` | A microbatch with a dependent row matches an ordinary pack to rounding, not bit for bit. Megatron-LM refuses the setting in the first forward that has a dependent row. |
| `policy.megatron_cfg.moe_router_load_balancing_type` without `global_aux_loss` | This loss reduces over the data-parallel ranks. A microbatch without a dependent row takes its rows times the ranks as the token count. A microbatch with a dependent row takes the tokens of the ranks. |
| `value.sequence_packing.share_prefixes` not `true` | The value model never reads the key. This rule also applies when the policy's option is off. |

The second table lists settings that are rejected because they have not run on a model with the option. Each rule can go with the test or the run on a model that covers it.

| Required setting | State |
|---|---|
| `policy.megatron_cfg.peft.enabled: false` | Not run with the option. |
| `policy.draft.enabled: false` | Not run with the option. |
| `policy.quant_cfg: null` | Not run with the option. |
| `loss_fn.score_centering: false` | Not run with the option. |
| `loss_fn.seq_logprob_error_in_loss: false` | Not run with the option. |
| `loss_fn.positive_example_nll_weight: 0` | Not run with the option. |
| `policy.megatron_cfg.pipeline_model_parallel_size: 1` | Not run on a model with the option. |

The block also rejects the flex dispatcher with the HybridEP backend: `policy.megatron_cfg.moe_token_dispatcher_type: flex` together with `policy.megatron_cfg.moe_flex_dispatcher_backend: hybridep`. No test of this repository runs a model with that dispatcher and the option. In a check outside the repository, HybridEP gave wrong gradients in some launches when another process used the same GPUs, with and without shared prompts in the packs. The cause is not known. This rule stays until the cause is known.

`validate_shared_prefix_model` runs once on each Megatron policy worker at setup, because its rules need the built model. It does not run when the option is off.

| Rule | Reason |
|---|---|
| The model does not slice its own inputs for context parallelism. | Such a model merges media into a row after the worker has shifted the row. |
| `policy.megatron_cfg.mtp_num_layers`, 0 when unset, equals the number of MTP layers of the built model. | The driver and the worker take the halo from the config key. The error names the value to set. |
| Megatron Bridge builds the model through `HybridModelProvider`. | Not run on another kind of model with the option. |

Two more rules run in the microbatch iterator, on every microbatch that has a dependent row (see [step 4](#how-it-works)):

- A model that packs its own sequences raises `NotImplementedError`.
- A dependent row that has no holder row before it, whose head differs from its holder row, or whose `token_mask` is nonzero on its prompt, raises `ValueError`. So does a dependent row when `router_excluded_rows` is set on it or on its holder row (see [Forest training](#forest-training)).

NeMo-RL repeats one of Megatron-LM's checks at startup, the one for `policy.megatron_cfg.batch_invariant_mode`. It does not repeat Megatron-LM's other checks of its own layers and settings. Megatron-LM refuses a layer or a setting that it cannot run with the fields in the first forward that carries them. That forward runs `check_shared_prefix_support` in [`megatron/core/shared_prefix/plan.py`](https://github.com/NVIDIA/Megatron-LM/blob/72f55ba4a9ef9a2c51d98cda1f400a8d3c356989/megatron/core/shared_prefix/plan.py) on the model. The list `_classes_without_support` in that file names module classes of `megatron/core` that do not handle the fields. The check raises for a model that holds a module of a listed class. It also raises for the settings that the modules of the model state in `shared_prefix_unsupported`. Such a run fails at the first microbatch that has a dependent row, after the first rollouts, not at setup. NeMo-RL does not call `check_shared_prefix_support` at setup.

The shared path of Megatron-LM's attention needs Transformer Engine 2.15 or newer. The Megatron backend installs the Transformer Engine that Megatron-LM pins. `pyproject.toml` records that version under `[[tool.uv.dependency-metadata]]`, and it is newer than 2.15.

## Forest training

Forest training (`token_capture.forest.enabled: true`) is supported. In forest training the reassembler writes one row per selected path of a rollout, or at most `token_capture.forest.max_rows_per_rollout` rows when that key is set, so the prompt groups of a step can have different row counts. The packer accepts any row count per prompt.

- The prompt of a row is the prompt of the first model call on its path.
- Rows share when that prompt has the same length and the same tokens. These are the first rows of the rollouts of a prompt group and the rows that branch under the same first call.
- A row that starts after a context rewrite, such as a compaction, has a different prompt. It stores its prompt whole unless another row of its microbatch starts with the same rewritten prompt.
- A row that is not valid has prompt length 0. It stores all its tokens and carries no loss. The rows of an invalid rollout are not valid. With `token_capture.forest.owner_failure_scope: row`, a failed row of a valid rollout is not valid either.
- With `token_capture.forest.mask_uncontinued_roots: true`, a masked root is a valid row with loss weight 0. It keeps its two prompt tags. It shares its prompt with the continued root that has the same prompt, as a holder row or as a dependent row.
- An execution-padding row is a copy of the last row of its training batch, written by the controller. When a step trains in chunks, the batch is the chunk. The copy carries no loss, and the controller gives it prompt length 0, so it stores all its tokens. It keeps the digest of the row it copies.
- The MoE expert-bias statistics skip the tokens that an execution-padding row or a row that is not valid stores (`router_excluded_rows`). They would still count a prompt that such a row left to another row, and would not count a prompt that another row left to it, so the worker raises on a microbatch in which such a row shares a prompt.
- Advantages are computed on the driver before packing. GRPO gives each rollout one advantage, and PPO runs GAE on each row. Packing does not change them.
- Rows that branch below the prompt share only the prompt. The tokens of the calls they have in common are stored once per row.

## Limits

- Sharing has one level and stops at the prompt. Rows with the same first assistant turn, or branch rows with the same parent call, share only the prompt.
- Any rows of a microbatch with the same prompt share, also across prompt groups. The advantages are computed on the driver from the group ids and do not depend on it.
- A dependent row returns 0 as the log probability at columns 0 to `held` inclusive.
- Token load across data-parallel ranks is not balanced. Bins are dealt round-robin, as in ordinary packing.
- `policy.sequence_packing.algorithm` is not used for a dispatch that shares prompts. The packer mode is next-fit for every configured algorithm.
- The token budgets bound stored tokens, not the tokens that attention gathers: attention gathers a prompt once per row that reads it. `max_sequences_per_bin` caps the rows of a microbatch.
- A model or a setting that Megatron-LM refuses with the fields fails at the first microbatch that has a dependent row, not at setup. The startup check itself rejects `policy.megatron_cfg.batch_invariant_mode` (see [Requirements](#requirements)).
- Teachers and the value model pack without sharing. So does a run of a launcher of another algorithm on the Megatron backend when its model passes the worker setup check (see [Requirements](#requirements)).
- A dispatch that holds one row without the digest tag packs without sharing. Rows restored from a data-plane checkpoint written before the tags existed run this way.
- FLOPs and MFU metrics count every row at its full length, so they overstate the work of a run that shares prompts.
- The synthetic first training pass (`async_rl.trainer_warmup`) runs ordinary packs only.
- Results agree with a run without the option to rounding, not bit for bit: Megatron-LM sums in another order. An MoE router behind a Mamba layer can therefore send a token with two nearly tied scores to another expert.

## How to test

Most unit tests of the feature are in files under `tests/unit/` whose name contains `shared_prefix`. `tests/unit/models/megatron/shared_prefix_builders.py` holds the builders that these files share. It imports no Megatron-LM module at the top, because driver-side test files import it.

- The driver-side tests need neither Megatron-LM nor a GPU. They cover the packer mode (`tests/unit/data/packing/`), the held counts that `shard_meta_for_dp` ships (`tests/unit/data_plane/`), the config rules (`tests/unit/models/policy/`) and the startup check of the legacy GRPO and PPO launchers (`tests/unit/algorithms/`). `tests/unit/data/packing/test_shared_prefix_driver_imports.py` checks that the packer, `shard_meta_for_dp`, the check of the prerequisites and the shared builders import no Megatron-LM module.
- The tests of the row tags that the rollout reassembler writes, including the rows of forest training, carry the `nemo_gym` marker (`tests/unit/data_plane/test_rollout_reassembler.py`, `tests/unit/experience/`).
- The Megatron-side tests carry the `mcore` marker and run in the Megatron lanes and the policy-worker lanes. `tests/unit/models/megatron/test_shared_prefix_data.py` runs the microbatch iterator without a model: the guards that raise, the router padding mask, a pack that is padded at its end, and four context-parallel ranks. `tests/unit/models/policy/test_megatron_worker.py` checks, in the source of the worker's constructor, the call of the worker setup check.
- `tests/unit/models/megatron/test_shared_prefix_parity.py` runs the same rows with and without the option through the worker path, and checks what the microbatch iterator emits for every microbatch. Most rows of its table use a table-lookup model whose logits depend only on the causal history of a token, so each run must match an fp64 computation on the unpacked rows in the log probabilities, the loss and the gradients. One of these rows has the row shapes of `token_capture.forest.enabled`. One row uses a small Megatron-LM `HybridModel` with a Mamba layer, an attention layer, one MTP layer and no MoE layer, and compares the log probabilities, the loss, the MTP loss and the gradients of its two runs. The file needs one GPU, and its TP and CP settings need up to four:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --extra mcore --group test pytest --mcore-only tests/unit/models/megatron/test_shared_prefix_parity.py
```

The five Megatron lane scripts `tests/unit/L0_Unit_Tests_Megatron_1.sh` to `_5.sh` export `NRL_REQUIRE_SHARED_PREFIX_TESTS=1`. The four policy-worker lane scripts (`L0_Unit_Tests_Megatron_Policy_*.sh`) do not: no test of those lanes needs the shared-prefix code of Megatron-LM. With it, a `--mcore-only` run fails when the installed Megatron-LM lacks `megatron.core.shared_prefix` or the `seq_prefix` field of `PackedSeqParams`. A test of the feature that needs GPUs then fails instead of skipping when it has too few. The exception is the parity test with TP 2 and CP 2 together, which needs four GPUs and skips in a lane that has fewer.

A pair of test-suite scripts runs the feature end to end on one node with Nemotron-Nano-12B-v2. The two runs differ only in `policy.sequence_packing.share_prefixes`, and a fixed few-shot block makes the prompt most of each row:

- `tests/test_suites/llm/grpo-nano-v2-12b-1n8g-megatron-single-controller-token_capture.sh` runs without the option. It checks `token_mult_prob_error`, the reward at step 30 against a floor, and that no rollout became a placeholder row.
- `tests/test_suites/llm/grpo-nano-v2-12b-1n8g-megatron-single-controller-token_capture-shared-prefix.sh` runs with the option. It runs the checks of the first script. It then checks that the medians of `timing/train/policy_and_reference_logprobs` and `timing/train/policy_training` stay below a fraction of the first run's medians. The fraction is `MAX_FRACTION_OF_DENSE` in the script.

Both scripts are listed in `tests/test_suites/disabled.txt`, so the nightly suite does not run them. The reward floor and the two medians of the first run are values in the scripts, taken from a run of the first script. A script fails after training while one of its values is empty.
