# Local rounds and triage

Steps 4 to 9 of [the workflow](SKILL.md#steps-and-gates): execute tests on GPU nodes, triage each round as a whole, apply fixes, and repeat until both validation tiers are green. The two tiers run in sequence:

- **Round A (steps 4–6):** Fast and inexpensive; catches API breaks in minutes.
- **Round B (steps 7–9):** Runs real nightly recipes for tens to hundreds of steps; catches numerical and performance regressions that small functional runs miss.

Do not start Round B until Round A is green—a broken API wastes an entire 8-GPU, multi-hour batch.

## What every run must guarantee

How images are built and how jobs are submitted depend on the cluster and are intentionally omitted here; follow the user's established GPU job workflow. Regardless of the submission mechanism, every run must guarantee the following:

- **Lock-built, immutable images:** Build the image from the lockfile committed in step 2; never hand-patch packages inside a running container. Record the image, its base image, the NeMo-RL and Automodel commits, and the `uv.lock` hash in `STATE.md`. Name images `nemorl-am-<sha12>-v<N>` and never overwrite an existing version.
- **Mounted checkout for code; rebuild for dependencies:** Mount the live checkout over the image's editable-install path rather than rebuilding for every code edit. Rebuild whenever dependencies change (`uv.lock`, NeMo-RL's `pyproject.toml`, or Automodel's `pyproject.toml`), then rerun at least the smoke test and the unit job before trusting older results.
- **Verified checkout imports:** Confirm before the first test—from a neutral directory—that both the driver environment and the Automodel policy worker environment import from the mounted checkout. Any job that fails this check is stale and its results must be discarded:
  ```bash
  cd /tmp && <python of the environment> -c 'import nemo_rl, nemo_automodel; print(nemo_rl.__file__, nemo_automodel.__file__)'
  ```
  Both printed paths must reside inside the checkout from which the job was launched. Because unit tests add the `automodel` extra to the driver, repeat this check with `uv run --locked --extra automodel python` before the first unit test.
- **Offline HF cache:** Load models and datasets from a local HF cache with `HF_HUB_OFFLINE=1`, matching CI for PRs from forks. Offline execution also catches offline-only bugs, such as partial snapshots left behind by vLLM's weight-only downloads. Before the first round, verify that everything the selected tests load is cached: recipe configs, functional scripts and their configs, and unit-test fixtures (for example, the smoke test loads `microsoft/DialoGPT-small`, which no recipe references).
- **Safe secret handling:** Read secrets (HF token, `WANDB_API_KEY`) from the environment; never embed them in commands, test lists, or logs.
- **Right-sized job budgets:** Size every job based on its test list. A job that hits its wall-clock limit leaves unreached tests without results and in-progress recipes without metrics. For recipes, budget each recipe's `NUM_MINUTES` plus roughly 10 minutes of startup overhead.

## How a round is run

Number rounds `round-01`, `round-02`, … in a single continuous sequence across Round A and Round B. Every rerun after fixes starts a new round so no log directory is ever overwritten. Each job in a round writes to its own directory `${bump_dir}/logs/round-NN/<job>/`, following [the naming table](SKILL.md#naming).

Each job executes its tests from the checkout root in the order listed in the tables below, continuing after failures. It records:

| File | Content |
|---|---|
| `env.txt` | Date, host, job ID, NeMo-RL commit and modified tracked file count, Automodel commit, `HF_HOME` and `HF_HUB_OFFLINE`, visible GPUs, and the import-check output |
| `summary.tsv` | One row per planned ID: `id`, `kind`, `status`, `exit code`, `seconds`, `log path`. Pre-populate every row with `NOT RUN` before the first test begins, and update each row as its test finishes |
| `<id>.log` | Full test output; run every command with stdin redirected from `/dev/null` |
| `<id>/metrics.json`, `<id>/run.log` | For recipes, copied from the recipe's result directory `tests/test_suites/<recipe>/` |

Assign each test's status in the following priority order:

| Status | Condition |
|---|---|
| `FAIL` | Command exits non-zero |
| `EMPTY` | Log contains `No tests collected; skipping.` (`tests/run_unit.sh` exits 0 when pytest collects nothing) |
| `INCOMPLETE` | Recipe exits 0, but the highest step in `metrics.json` is below the script's `MAX_STEPS` (recipes check thresholds only after reaching `MAX_STEPS`) |
| `PASS` | None of the above |
| `NOT RUN` | Job terminated before the test completed |

```bash
max_steps=$(grep -oE '^MAX_STEPS=[0-9]+' tests/test_suites/<recipe>.sh | cut -d= -f2)
reached=$(jq '[.[] | keys[] | tonumber] | max // 0' tests/test_suites/<recipe>/metrics.json)
```

Before starting any recipe, delete its result directory `tests/test_suites/<recipe>/`—otherwise the recipe script exits 0 immediately without running if an older `metrics.json` already reached `MAX_STEPS`.

Only `PASS` counts as passing. Read results from `summary.tsv` rather than the scheduler's log, and record each job ID alongside its log path in `STATE.md`.

## Round A: fast tier

Round A consists of four parts. Static checks require no GPU; jobs 1 and 2 run in parallel on one node each (~1–2 h and ~2 h) and are rerun on every loop iteration; job 3 covers the broader CI L1 set and runs once jobs 1 and 2 are green, then again in the final run.

The goal is for CI to surface nothing new: every Automodel-backed test that CI L1 executes either has a local row here or is explicitly listed in the report as deferred to CI with a reason.

### Static checks (no GPU)

CI runs these checks before any GPU test, so a failure here wastes an entire CI round. Run them after every batch of fixes wherever CPU work is executed. Kind is `static`.

| ID | Command | CI job mirrored |
|---|---|---|
| `static-lock` | `uvx uv@<pinned uv> lock --check` | Lockfile check |
| `static-lint` | `uv run --group dev pre-commit run --all-files --show-diff-on-failure` | Lint check: ruff, formatting, pyrefly, config minimization |
| `static-configs` | `cd tests && PYTHONPATH=.. uv run --no-sync pytest unit/test_recipes_and_test_suites.py unit/test_config_validation.py` | CPU config tests: validates every recipe and example config against the schema |
| `static-stale-names` | Repo-wide `git grep` for every identifier removed or renamed in step 3 | None (stale names in docs or comments pass all automated tests) |
| `static-commits` | Verify every commit on both branches is signed off (`-s`) and follows Conventional Commits | DCO and PR title checks |

### Job 1: smoke and unit tests

These mirror CI's `L0_Unit_Tests_Automodel{,_2}` and `L0_Unit_Tests_Automodel_Policy_{1,2,3}` shards, focused on the highest-signal files. Because `tests/run_unit.sh` pins `CUDA_VISIBLE_DEVICES=0,1`, tests within a single job run sequentially; parallelize across jobs, not within one.

Run rows in the order listed. Kind is `smoke` for the first row and `unit` for the rest. Rows listing file paths execute:
```bash
uv run --extra automodel bash -x ./tests/run_unit.sh <files> --hf-gated --automodel-only
```
(with paths relative to `tests/`). Rows listing a full command run as written.

`--hf-gated` enables tests that load gated models (fixtures use the `meta-llama/Llama-3.2-1B` tokenizer). If gated models are unavailable, omit `--hf-gated` and document those tests in the report as covered by CI only.

| ID | Files or command | Covers | Why it matters for a bump |
|---|---|---|---|
| `smoke-extra-installed` | `uv run --no-sync bash ./tests/functional/test_automodel_extra_installed_correctly.sh` | Imports of `nemo_automodel`, `NeMoAutoModelForCausalLM`, `flash_attn`, `AutomodelCheckpointManager` | Cheapest check that dependencies themselves are intact; if this fails, stop and fix the environment first |
| `unit-assets` | `uv run tests/unit/prepare_unit_test_assets.py` | Prepares assets loaded by unit tests | Must run before unit tests |
| `unit-policy-worker` | `unit/models/policy/test_automodel_worker.py` | Training, logprobs, offload, checkpoint save/load, mixed precision, refit info, MoE gate bias | Closest to the real call path; Automodel API breaks appear here first (must pass) |
| `unit-setup` | `unit/models/automodel/test_automodel_setup.py` | Model construction, FSDP/TP parallelization, config forwarding | Breaks on any constructor or signature change |
| `unit-train` | `unit/models/automodel/test_automodel_train.py` | Train/forward pass, loss, micro-batching | Core training path |
| `unit-checkpoint` | `unit/models/automodel/test_automodel_checkpoint.py` | DCP/HF save/restore, checkpointer options, key-mapping workarounds and tripwires | Automodel checkpointing changes frequently; tripwires flag upstream behavior shifts |
| `unit-checkpoint-engine` | `unit/models/policy/test_automodel_checkpoint_engine.py` | Weight iterator feeding vLLM refit | Broken refit causes generation and training to diverge |
| `unit-context-parallel` | `unit/models/automodel/test_automodel_context_parallel.py` | Forward and gradient parity through the CP sharder | CP depends on Automodel's internal sequence layout |
| `unit-lora` | `unit/models/automodel/test_lora.py unit/models/automodel/test_lora_expert_refit.py` | LoRA patching, forward/backward, expert LoRA merge | LoRA patches Automodel modules directly |
| `unit-moe-utils` | `unit/models/automodel/test_router_replay.py unit/models/automodel/test_automodel_utils.py` | MoE router replay, model-class mapping, dispatcher release | MoE code relies on Automodel internals |
| `unit-value-worker` | `unit/models/value/test_automodel_value_worker.py` | Value model built on a base LM (new `score` head) | Task heads load via a stricter path than policies; a past bump broke only this test |
| `unit-draft` | `unit/models/automodel/draft/` | Draft models | Along with the next three rows, covers the remaining files in CI's Automodel shards locally |
| `unit-data-logprob` | `unit/models/automodel/test_automodel_data.py unit/models/automodel/test_automodel_local_logprob_chunks.py unit/models/automodel/test_logprob_memory.py` | Data handling and logprob chunking | Same as above |
| `unit-policy-types-refit` | `unit/models/policy/test_automodel_types.py unit/models/policy/test_worker_refit_signatures.py` | Policy types and refit signatures | Same as above |
| `unit-vllm-refit-loss-mask` | `unit/models/generation/test_vllm_generation.py unit/algorithms/test_filtered_token_loss_mask.py` | Automodel-marked vLLM generation (refit) and filtered-loss-mask tests | Same as above |
| `unit-algorithms` | `uv run --no-sync bash -x ./tests/run_unit.sh unit/algorithms/ --hf-gated` | Losses, advantage estimation, training-loop helpers | Consume tensors returned by Automodel; shape or dtype changes surface here |
| `unit-models-shared` | `uv run --no-sync bash -x ./tests/run_unit.sh unit/models/ --ignore=unit/models/generation/ --hf-gated` | Model tests from CI's `L0_Unit_Tests_Models` shard run *without* the `automodel` extra (HF helpers, policy interfaces, worker selection) | Catches code importing `nemo_automodel` when the extra is not installed |

### Job 2: functional and research tests

Small-scale end-to-end runs (Qwen3-0.6B class models, 2 GPUs, 2–5 steps), each with built-in assertions. Kind is `functional` for `func-*` rows and `research` for `research-*` rows. Every `func-*` row except `func-automodel-shard` runs:
```bash
uv run --no-sync bash ./tests/functional/<script>
```

| ID | Script or command | Scenario | Assertions |
|---|---|---|---|
| `func-grpo` | `grpo.sh` | GRPO main path: Automodel training, vLLM generation, and refit | `gen_kl_error < 0.002`, `probs_ratio` in `[0.79, 1.21]` |
| `func-sft` | `sft.sh` | SFT | Step-3 `train/loss < 5.9` |
| `func-dpo` | `dpo.sh` | DPO with a reference model | Step-3 loss `< 0.8` |
| `func-distillation-tp2-cp2` | `distillation.sh` | Distillation with Automodel TP=2 and CP=2 | Step-3 loss `< 1.0` |
| `func-vlm-grpo` | `vlm_grpo.sh` | VLM (Qwen2.5-VL-3B), 5 steps | `token_mult_prob_error < 1.05` |
| `func-ppo-value` | `ppo_automodel.sh` | PPO with a value model | `token_mult_prob_error`, `probs_ratio` |
| `func-rm` | `rm.sh` | Reward model trained from a base LM (2 GPUs); `score` head absent from checkpoint | Completes; new `score` head loads properly |
| `func-automodel-shard` | `bash ./tests/functional/L1_Functional_Tests_AutoModel.sh` | CI's Automodel shard: LoRA (DPO/GRPO/SFT, async, non-colocated), ref-anchor resume, import check | Each script's built-in checks |
| `research-flow-grpo-unit` | `cd research/flow_grpo && uv sync --locked --inexact --group test && uv run --no-sync pytest tests/unit` | Research project calling Automodel's diffusion pipeline (run as in CI) | Project's unit tests |
| `research-flow-grpo-func` | `cd research/flow_grpo && uv sync --locked --inexact --group test && uv run --no-sync bash tests/functional/flow_grpo.sh` | Same project's functional test | Project's functional tests |

Include every additional `research/*` project whose code imports `nemo_automodel` (identified in step 2's scan) using the same two commands for `research/<p>`.

### Job 3: the wider functional set

Additional Automodel-backed scripts from CI's L1 functional shards not already covered by job 2. These exercise surrounding trainer paths that break less frequently during bumps but are still gated by CI: cross-GPU refit, async training, checkpoint/resume, additional algorithms, and data-plane backends.

Kind is `functional`; the ID is `func-` followed by the hyphenated script name, and each runs `uv run --no-sync bash ./tests/functional/<script>`. Distribute rows across as many jobs as the node budget allows.

| CI shard | Scripts | Covers |
|---|---|---|
| `L1_Functional_Tests_GRPO_1` | `grpo_frozen_env.sh`, `gdpo.sh`, `grpo_multiple_dataloaders.sh`, `grpo_dp_simple.sh`, `grpo_dp_mooncake.sh` | Frozen environment without `uv run`, GDPO, resume equivalence with multiple dataloaders, data-plane backends |
| `L1_Functional_Tests_GRPO_2` | `gdpo_async_grpo.sh`, `grpo_multiturn.sh`, `grpo_non_colocated.sh`, `grpo_non_colocated_reload_refit.sh`, `grpo_nixl_non_colocated.sh`, `grpo_async_replay_buffer_checkpoint.sh` | Separate-GPU training/generation, reload and NIXL refit, async GRPO with replay-buffer checkpoint and restart |
| `L1_Functional_Tests_GRPO_3` | `grpo_rm_env.sh`, `grpo_topp_topk.sh` | Reward-model environment (sequence classification head), sampling parameters in the logprob path |
| `L1_Functional_Tests_SFT` | `sft_avlm.sh` | Audio-visual SFT (requires media dependencies) |
| `L1_Functional_Tests_PPO_1` | `ppo_non_colocated.sh` | PPO with policy, value model, and generation on separate GPUs |
| `L1_Functional_Tests_Other_2` | `xtoken_native_chat.sh`, `prorlv2.sh` | Cross-tokenizer chat, ProRLv2 |
| `L1_Functional_Tests_SingleController_1` | `grpo_dp_single_controller.sh`, `grpo_dp_single_controller_reload_refit.sh` | Single-controller entry point and refit |

**Deferred to CI** (document these explicitly in the report):

- **Megatron-backed scripts** (`*megatron*`, `grpo_nccl_reshard_refit.sh`, `sft_*_energon`, `sft_*resume_diamond`, and `Megatron_*` shards): unaffected by an Automodel bump.
- **`xtoken_off_policy_distillation.sh`**: uses a gated Llama student model.
- **Gym, SGLang, TRT-LLM, and GB200 shards**: require dedicated images or hardware. Run `grpo_sglang_sync.sh` or `grpo_trtllm_automodel_colocated.sh` locally only if the impact table touches that backend's refit path and the image includes its extra.

Before adding any script from a shard to a local job, verify that it does not enable `policy.megatron_cfg`.

### Final run: CI's own unit shards

For the final Round A run before exiting the loop (step 6), replace job 1 with CI's own unit shard scripts so local coverage matches CI L0 exactly, while keeping jobs 2 and 3 unchanged. Kind is `unit`; split shards across jobs by ID prefix.

| ID | Command | Job |
|---|---|---|
| `ci-automodel-1` | `bash tests/unit/L0_Unit_Tests_Automodel.sh` | `ci-automodel` |
| `ci-automodel-2` | `bash tests/unit/L0_Unit_Tests_Automodel_2.sh` | `ci-automodel` |
| `ci-policy-1` | `bash tests/unit/L0_Unit_Tests_Automodel_Policy_1.sh` | `ci-policy` |
| `ci-policy-2` | `bash tests/unit/L0_Unit_Tests_Automodel_Policy_2.sh` | `ci-policy` |
| `ci-policy-3` | `bash tests/unit/L0_Unit_Tests_Automodel_Policy_3.sh` | `ci-policy` |
| `ci-shared-models` | `bash tests/unit/L0_Unit_Tests_Models.sh` | `ci-shared` |
| `ci-shared-algorithms` | `bash tests/unit/L0_Unit_Tests_Algorithms.sh` | `ci-shared` |
| `ci-shared-other` | `bash tests/unit/L0_Unit_Tests_Other.sh` (also runs every `research/*/tests/unit`) | `ci-shared` |

The `L0_Unit_Tests_Vllm_{1,2,3}` shards cover the generation side of refit. Add them as `ci-vllm-1` through `ci-vllm-3` whenever the impact table touches weight names, dtypes, or the refit iterator.

### Round A passes when

Every ID passes on the current NeMo-RL `HEAD` and pointer in a single full run after the last fix: static checks, [CI unit shards](#final-run-cis-own-unit-shards), job 2, and job 3.

`EMPTY` (pytest collected nothing), `INCOMPLETE`, and `NOT RUN` all count as failures. Only two failure types may remain, each documented in the round report:

- **Pre-existing:** Fails identically on the base image without the bump (verified via [Baseline check](#baseline-check)).
- **Flaky:** Passes on an unchanged rerun.

## Round B: nightly recipes

1 node × 8 GPUs per recipe. Each recipe script validates its own thresholds via `tests/check_metrics.py` once it reaches `MAX_STEPS`.

The ID prefix (`b1`–`b8`) groups recipes into batches of at most ~3.5 hours each; regroup if your cluster's job time limit is shorter. Run the core set (`b1`–`b4`) first, then run the extended set (`b5`–`b8`) once the core set is green.

Launch as many batches concurrently as the user's node budget permits. Continue launching remaining batches even if early ones fail, *unless* the failure indicates an API or image break that would affect every recipe (in which case, fix that first). Triage once all batches have completed.

Kind is `recipe`, and every row runs `bash tests/test_suites/<recipe>.sh`.

| ID | Recipe | Steps, budget | Represents | Key thresholds |
|---|---|---|---|---|
| `b1-sft-gpt-oss-20b-ep8` | `llm/sft-gpt-oss-20b-1n8g-automodel-ep8` | 50, ~30 min | Cheapest convergence baseline: SFT on MoE with EP=8 | step-1 loss `< 7.0`, step-50 loss `< 0.35`, step-50 `grad_norm` in `(8.0, 14.0)` |
| `b1-dpo-nanov3-30b3ab-ep8` | `llm/dpo-nanov3-30B3AB-1n8g-automodel-ep8.v2` | 15, ~30 min | DPO with a reference model | step-1 loss within `0.0005` of `ln 2`, step-11 loss `< 0.61`, step time `< 6.5 s` |
| `b1-distill-qwen3-32b-to-4b-tp2` | `llm/distillation-qwen3-32b-to-4b-base-1n8g-automodel-tp2-dynamicbatch.v1` | 20, ~2 h | Distillation with TP=2 (TP replica gradient handling) | step-1 loss `< 1.5`, step-20 loss `< 0.3`, step-20 val accuracy `> 0.05` |
| `b2-grpo-qwen2.5-math-1.5b` | `llm/grpo-qwen2.5-math-1.5b-instruct-1n8g-automodel.v3` | 450, ~2 h | Main GRPO convergence baseline | `token_mult_prob_error < 1.1`, step time `< 25 s` |
| `b2-grpo-qwen3-8b-lora` | `llm/grpo-qwen3-8B-base-1n8g-automodel-lora` | 20, ~40 min | LoRA and refit | `gen_kl_error < 0.0013`, reward `> 0.35` |
| `b3-vlm-grpo-qwen2.5-vl-3b` | `vlm/vlm_grpo-qwen2.5-vl-3b-instruct-clevr-1n8g-automodel.v1` | 200, ~2 h | VLM | reward `> 0.9` |
| `b3-grpo-nanov3-30ba3b-ep8` | `llm/grpo-nanov3-30BA3B-1n8g-automodel-ep8.v2` | 10, ~50 min | MoE with EP=8 (Automodel MoE and DeepEP path) | Recipe's own checks |
| `b4-grpo-moonlight-16b-ep8` | `llm/grpo-moonlight-16b-automodel-1n8g-ep8` | 30, up to 3 h | Second MoE model | `grad_norm` in `(0.1, 0.2)` |
| `b5-ppo-qwen2.5-1.5b-valuetp2-cp2` | `llm/ppo-qwen2.5-1.5b-gsm8k-1n8g-automodel-valuetp2-cp2` | 40, ~1 h | PPO with value model (task head) on TP=2, CP=2 | step-40 reward `> 0.75`, val accuracy `> 0.65` |
| `b5-ppo-qwen2.5-1.5b-noncolocated` | `llm/ppo-qwen2.5-1.5b-gsm8k-1n8g-automodel-noncolocated` | 40, ~1 h | PPO with separate-GPU training and generation | `token_mult_prob_error < 1.1`, `max_seq_mult_prob_error < 1.2`, step-40 reward `> 0.75` |
| `b5-grpo-qwen3-8b-lora-merged` | `llm/grpo-qwen3-8B-base-1n8g-automodel-lora-merged` | 20, ~40 min | LoRA with merged-weight refit | `gen_kl_error < 0.0013`, reward `> 0.35`, step time `< 80 s` |
| `b6-vlm-grpo-gemma4-e4b` | `vlm/vlm_grpo-gemma4-e4b-geo3k-1n8g-automodel` | 20, ~1.5 h | Second VLM family (Gemma) | `token_mult_prob_error < 1.05`, `gen_kl_error < 0.001`, reward `> 0.4` |
| `b6-dapo-gemma4-e2b` | `llm/dapo-gemma4-e2b-it-1n8g-automodel` | 20, ~1.5 h | Second dense family (Gemma), DAPO | All losses finite, `token_mult_prob_error < 1.05`, `gen_kl_error < 0.001` |
| `b7-vlm-grpo-nemotron-omni-ep8` | `vlm/vlm_grpo-nemotron-omni-30ba3b-clevr-1n8g-automodel-ep8.v2` | 10, ~2 h | VLM on MoE with EP=8 | max reward `> 0.5` |
| `b8-prorlv2-qwen2.5-math-1.5b` | `llm/prorlv2-qwen2.5-math-1.5b-instruct-1n8g-automodel.v2` | 450, ~2.5 h | ProRLv2 long run | `token_mult_prob_error < 1.1` overall and at step 450 |

If a recipe's model cannot be loaded (e.g., a gated model without a token, or a model too large for the nodes), skip it and add an explicit row in the report—never substitute it silently. Multi-node nightly recipes (`2n`, `4n`, and larger) stay with CI unless the user's node budget accommodates them.

Recipes log to W&B; record each run's W&B link in the round report alongside its threshold results.

**VLM media dependencies:** `tests/test_suites/llm/common.env` invokes `tools/install_audio_deps.sh` for VLM and audio recipes unless `torchcodec` already imports, and that script requires root and network access. Test `uv run --no-sync python -c "import torchcodec"` in the first job; if it fails, run VLM recipes only in an environment where those installs work, or defer them to CI and note this in the report.

### Round B passes when

Every recipe meets all of its thresholds on the current `HEAD` and pointer, and Round A remains green on the same commit. Never edit a threshold to make a recipe pass; an unmet threshold requires [escalation](SKILL.md#when-to-stop).

## Extend the plan

The default tables are a baseline floor. After step 3, add targeted tests for any impact row not already covered by the defaults:

| If the impact touches | Add |
|---|---|
| A specific model family (changed Automodel implementation, conversion mapping, or state-dict adapter) | The cheapest nightly recipe or functional test for that family; for task-head or loading changes, include a second model family as well |
| MoE, DeepEP, or router replay | Prioritize `b3-grpo-nanov3-30ba3b-ep8` in the first Round B batches, plus an R3 router-replay functional test if router replay changed |
| Speculative decoding or draft models | `grpo-qwen3-8b-4n8g-automodel-{dspark,dflash,eagle3}` (4 nodes; if this exceeds the node budget, defer to CI and note it in the report) |
| Checkpoint save/resume | `grpo_automodel_ref_anchor_resume.sh`, plus a recipe with `checkpointing.enabled=True` resumed once |
| Sequence classification / reward models | `rm.sh`, `ppo_automodel.sh`, and the value-worker unit tests |

Assign each added test an ID following [the naming scheme](SKILL.md#naming) (e.g., `func-<scenario>` or `b<batch>-<algo>-<model>`), and note in the round report which impact rows it covers. Any impact row left untested remains `unverified` in `reports/impact.md`.

## Triage and fix

Every round ends with one consolidated report and one batch of fixes—not one-off fixes per failing test. In step 8, wait until every batch of [Round B](#round-b-nightly-recipes) completes before applying fixes; pushing a fix mid-batch invalidates the remaining running jobs against the new commit.

### Draft the round report

Compile the report from every `summary.tsv` produced in the round:

1. List every ID whose status is not `PASS`, along with its status and log path (`NOT RUN`, `EMPTY`, and `INCOMPLETE` are all failures).
2. Assign each failure an error signature extracted from its log in priority order: (a) pytest `E` lines of the first failing test, (b) the last exception that is not a Ray wrapper (`RayTaskError`, `ActorDiedError`), or (c) the failed `check_metrics.py` assertion.
3. Group failures by signature, listing the affected test IDs and log paths under each. One signature equals one finding.
4. Summarize what passed.

Always read each group's full log—the signature tells you *where* to look, not *what* is wrong.

Structure `reports/round-NN.md` as follows:

```markdown
# Round NN (step 4|8): <image name>, NeMo-RL <sha12>, Automodel <sha12>
Jobs: <job ids, log paths>    Results: logs/round-NN/<job>/summary.tsv
Result: <passed>/<total>; <distinct signatures> signatures

## Findings
| # | Signature | Tests | Class | Root cause (one line, with file:line) | Fix location | Fix / next action |

## Fixes made after this round
- <repo> <commit sha12>: <what>, tests rerun: <ids>

## Carried over
- <pre-existing / flaky / escalated items with evidence>
```

Update the **Rounds** table and **Open issues** section in `STATE.md` at the same time.

### Classify each signature

| Class | Typical evidence | Where to fix |
|---|---|---|
| `environment` | Startup NCCL/timeout error, node failure, missing cached model/dataset, network error, or wall-clock kill | Fix environment (cache, time budget, batch split) and rerun; no code change |
| `stale image` | Import check in `env.txt` resolves outside the checkout, or an environment lacks a new dependency | Mount checkout over editable-install path; rebuild image if dependencies changed ([guarantees](#what-every-run-must-guarantee)) |
| `NeMo-RL adaptation` | `AttributeError`, `TypeError`, `ImportError`, or shape mismatch at a NeMo-RL → Automodel call site; test mock encoding the old API | NeMo-RL commit (following step 3 rules) |
| `Automodel regression` | Failure inside `nemo_automodel` when NeMo-RL calls the documented API correctly and the old pointer passed | Fork commit ([Automodel fixes](#automodel-fixes)) + NeMo-RL pointer commit |
| `behaviour or numerics` | No exception, but a metric threshold misses (loss, `token_mult_prob_error`, `gen_kl_error`, reward, grad norm, memory, step time) | Diagnose root cause first (see [Numerics failures](#numerics-failures)) |
| `pre-existing` | Fails identically on the base image without the bump ([Baseline check](#baseline-check)) | None in this bump; document in the report |
| `flaky` | Passes on an unchanged rerun | Rerun once and record both runs; a second failure is not flaky |
| `NOT RUN` | Row in `summary.tsv` was never updated (job hit time limit or crashed early) | Check job log for cause; rerun missing IDs, splitting the batch if too long |
| `EMPTY` | Pytest collected zero tests | Moved/renamed test file or dropped `automodel` marker; fix test list or marker |
| `INCOMPLETE` | Recipe exited 0 before reaching `MAX_STEPS` | Check why it stopped (exhausted data/epochs, early-stop condition, changed config key); an unchecked recipe has not passed |

### Baseline check

When a failure may predate the bump, rerun that exact ID *without* the bump: on the base image, with nothing mounted over its editable-install path, running from the image's own checkout. Store outputs in `logs/round-NN/baseline/`. Keep the exact same HF environment as the bump run—a baseline that fails due to cache differences either masks a real regression or fabricates a pre-existing failure.

- **Same failure on baseline:** Pre-existing. Record both log paths and move on.
- **Passes on baseline:** Caused by the bump; must be fixed.

### Numerics failures

Never patch a numerical regression without identifying its cause:

1. Rerun the recipe once on the same commit to rule out flakiness.
2. Run the same recipe on the base image without the bump. If it fails identically, it is pre-existing.
3. Compare step-1 metrics between both runs. Divergence at step 1 points to model construction, weight loading, or initialization (a silent model-implementation switch, an uninitialized head, or a dropped key). Divergence that grows over later steps points to the optimizer, gradient sync, or refit.
4. Review step 3's [silent-change checklist](fork-and-adapt.md#silent-change-checklist) against the recipe's model family and parallel layout.

If the root cause is an intentional upstream behavior change, deciding whether to keep or adopt it belongs to the user. [Escalate](SKILL.md#when-to-stop) with metrics and W&B links from both runs. Never alter a threshold to make a recipe pass.

## Automodel fixes

Every fork commit is a future upstream Automodel PR, so hold it to upstream's quality bar from the start:

- **Fix the root cause:** Address the underlying issue in Automodel rather than the symptom observed in NeMo-RL. Before classifying something as an Automodel bug, confirm NeMo-RL calls the API as documented in the target source.
- **Keep the fix narrow:** Relax only the specific case that broke while keeping all other failures loud. For example, if a loader rejects a missing key, tolerate only legitimately new keys and continue failing on missing backbone weights.
- **Test across multiple model families and layouts:** A fix working for one family can silently break another (for instance, a missing-head fix worked for Qwen2 but left Gemma3's head uninitialized because Gemma3 skips HF initialization). Validate at least two model families and both single-process and FSDP2 layouts.
- **Write upstream-grade tests:** Add the smallest CPU test asserting both the expected behavior and the failure modes that must still raise. Run it against the unfixed code as a negative control and record that it fails there. Then run Automodel's test files for the modified module along with Automodel's lint and annotation checks. CPU-only tests need no GPU job; anything touching a GPU runs inside one.
- **One commit per fix:** Use Conventional Commits with `-s`, include the test in the same commit, move the NeMo-RL pointer ([moving the pointer](fork-and-adapt.md#moving-the-pointer-after-a-fork-fix)), and record the commit in `STATE.md` as `upstream PR: needed` along with a one-paragraph summary (scenario, root cause, fix) ready to paste into the upstream PR.

## NeMo-RL fixes

Follow [contributing](../contributing/SKILL.md), [the scope rules](SKILL.md#scope), and step 3's [migration rules](fork-and-adapt.md#migrate). Watch out for two common traps during fix loops:

- **Do not work around Automodel bugs in NeMo-RL** just to turn a round green. If a proper fork fix will take substantial time, pause and consult the user instead.
- **Preserve real test coverage.** When updating a test for a changed contract, verify that it still exercises the real code path rather than a mock of it.

## Rerun policy

- **After any fix:** Rerun the failed IDs plus every ID that exercises the modified code path (e.g., a checkpoint fix reruns `unit-checkpoint`, `unit-policy-worker`, `func-automodel-shard`, and the resume test).
- **Before exiting a loop:** Run the entire tier once on the final commit. Partial reruns spread across different commits do not validate the final commit.
- **After a code fix during Round B (NeMo-RL or Automodel):** Rerun Round A as well. Config-only or environment fixes require rerunning only the affected recipes.
- **After an image rebuild:** Rerun at least the smoke test and the unit job before trusting older results.
