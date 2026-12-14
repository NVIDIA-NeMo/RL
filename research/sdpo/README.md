# SDPO: Self-Distillation Policy Optimization

This project implements SDPO from [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802) (Hübotter et al., 2026) on NeMo RL.

For foundational GRPO concepts (rollout groups, clipped policy gradients), see the [GRPO guide](../../docs/guides/grpo.md). SDPO keeps the GRPO rollout phase and replaces the scalar group-relative advantage with a logit-level distillation target.

## How It Works

The same policy plays two roles. As the *student* it answers the question `x`. As the *self-teacher* it sees `x` plus feedback `f` on that answer and re-scores the answer token by token. The loss distills the teacher into the student:

```
L(θ) = Σ_t KL( π_θ(· | x, y_<t)  ‖  stopgrad π_θ(· | x, f, y_<t) )
```

Each training step:

1. **Rollout**: sample `sdpo.num_generations_per_prompt` responses per prompt with vLLM and score them with the environment.
2. **Teacher prompt**: for each rollout build the reprompted input (`build_sdpo_teacher_data`). With `sdpo.feedback_source: "combined"` the feedback is another successful rollout of the same group, or the environment's textual output when the group has none. A rollout is never shown its own response; rollouts with no feedback are excluded from the loss.
3. **Updates**: shuffle the step's rollouts and split them into mini-batches of `policy.train_global_batch_size`. Before every optimizer update, with the weights at that point:
   - take the student's top-K token ids at every response position and evaluate the teacher's log-probs at those ids;
   - with `sdpo.teacher_regularization: "trust_region"`, mix them with the log-probs of the frozen initial policy (paper A.2);
   - minimize the divergence over the K ids plus one remainder bucket on both sides (paper A.3), with clipped rollout importance weights. The loss is the token mean per rollout, averaged over the mini-batch.

## Components

| Component | Path |
|---|---|
| Training loop, teacher prompt construction, top-K alignment | `research/sdpo/sdpo/algorithms/sdpo.py` |
| `SDPOLossFn` | `research/sdpo/sdpo/algorithms/loss.py` |
| Policy-worker environment selection | `research/sdpo/sdpo/actor_environments.py` |
| LiveCodeBench v6 dataset (same problems in both splits; training reward on half of each problem's tests) | `research/sdpo/sdpo/data/livecodebench.py` |
| Entry point | `research/sdpo/run_sdpo.py` |
| Configs | `research/sdpo/configs/` |

The project relies on a few generic hooks in core `nemo_rl`:

- `Policy.get_logits_at_indices`: evaluate the logits at caller-given token ids, optionally with the full-vocabulary logsumexp (`return_logsumexp`). Automodel backend only; not supported with context parallelism.
- `Policy.get_reference_policy_logits_at_indices`: the same forward under the frozen reference weights.
- `prepare_loss_input`: full-vocabulary top-k log-probs for losses that set `full_vocab_topk_logprobs` (the K+1 tail buckets), and current log-probs for distillation losses that need them.
- Native vLLM rollouts read a per-request sampling profile from the generation batch (`sampling_params`), which `validate()` sets to the validation sampling settings.
- The LiveCodeBench processor and environment (`livecodebench_processor`, `livecodebench`).

## Quickstart

Run from this project directory:

```bash
cd research/sdpo
uv sync --locked --inexact --group test
```

GSM8K with Qwen2.5-1.5B-Instruct on one GPU:

```bash
uv run --locked --no-sync python run_sdpo.py --config configs/sdpo_gsm8k_1B.yaml
```

LiveCodeBench v6 with Qwen3-8B (the paper's rich-feedback setting):

```bash
uv run --locked --no-sync python run_sdpo.py --config configs/sdpo_livecodebench_8B.yaml
```

Any config value can be overridden on the command line, for example `sdpo.max_num_steps=20 sdpo.seed=1`. The LiveCodeBench configs log to Weights & Biases by default; pass `logger.wandb_enabled=false` to turn that off.

## Configs

| Config | Task | Model | Notes |
|---|---|---|---|
| `sdpo_livecodebench_8B.yaml` | LiveCodeBench v6 | Qwen3-8B | Follows the paper's hyperparameter table for the rich-feedback setting. |
| `grpo_livecodebench_8B.yaml` | LiveCodeBench v6 | Qwen3-8B | GRPO baseline with the paper's GRPO settings. Run from this project directory with `../../examples/run_grpo.py`, so that the project's dataset is importable. |
| `sdpo_gsm8k_1B.yaml` | GSM8K | Qwen2.5-1.5B-Instruct | Small example on one GPU. Not a paper setting: unregularized teacher, solutions as the only feedback, one update per step. |

Main `sdpo.*` keys:

| Key | Meaning |
|---|---|
| `success_reward_threshold` | Reward at or above which a rollout counts as solved. |
| `feedback_source` | What the teacher is shown: `peer_rollout` (default; another successful rollout), `env_feedback` (the environment's output for a failed rollout) or `combined` (another successful rollout, else the environment's output). |
| `topk_logits_k` | K, the number of token ids per position in the loss. |
| `teacher_regularization`, `teacher_mix_coef` | `none` (default) or `trust_region`, and the weight of the current policy in the mix (paper: 0.01). |
| `max_reprompt_len` | Token limit of the teacher prompt. |

Main `loss_fn.*` keys: `kl_type` (`reverse`, the paper's setting with feedback; `js`, its setting without feedback; or `forward`) and `rollout_importance_sampling_clip`.

## Differences From the Paper

- The EMA teacher is not implemented. The trust-region teacher is used instead.
- The SDPO+GRPO hybrid from the paper is not included.
- The trust-region mix of log-probs is not renormalized; its missing mass goes into the remainder bucket. The effect vanishes as `teacher_mix_coef` goes to 0.
- With `feedback_source: "combined"`, a failed rollout whose group has a solution is shown the solution alone, as in the reference implementation. The template printed in the paper shows the solution and the environment output together.
- Only `kl_type: "reverse"` has been run end to end. `js`, the paper's divergence for its experiments without feedback, is covered by unit tests only, and no config for that setting is included.

## Tests

```bash
cd research/sdpo
uv run --locked --group test pytest tests/unit
bash tests/functional/sdpo.sh   # 2 training steps on GSM8K, needs 1 GPU
```

## Results

LiveCodeBench v6 with Qwen3-8B: 131 validation problems, 4 samples per problem, validation accuracy in %. Each run is 90 training steps on one node with 8 GPUs. Values are the mean ± standard deviation over 3 seeds (42, 1, 2).

| | Best up to step 90 | Step 80 | Step 90 |
|---|---|---|---|
| SDPO, this project | 48.3 ± 0.8 | 47.8 ± 1.3 | 48.2 ± 0.6 |
| SDPO, reference implementation | 49.5 ± 2.0 | 48.9 ± 2.8 | 49.4 ± 2.1 |
| GRPO, this project | 42.3 ± 1.1 | 41.9 ± 1.1 | 42.1 ± 0.9 |
| Paper | 50.6 ± 0.9 (Table 4) | 48.8 ± 0.6 SDPO, 41.2 GRPO (Table 9) | |

![Validation accuracy on LiveCodeBench v6: mean and standard deviation over 3 seeds for SDPO, the reference implementation and GRPO](assets/livecodebench_val_accuracy.png)

Lines are the mean of 3 seeds and bands are ± one standard deviation. Diamonds are the paper's values at step 80.

The reference implementation is [lasgroup/SDPO](https://github.com/lasgroup/SDPO) with its trust-region teacher, run unchanged on the same hardware. SDPO in this project is about 6 points above GRPO and about 1 point below the reference implementation's mean, inside that implementation's seed spread.

Per-seed validation accuracy:

| Run | Seed | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SDPO | 42 | 31.5 | 40.3 | 43.1 | 45.4 | 45.6 | 47.1 | 47.1 | 48.1 | 48.5 | 48.3 |
| SDPO | 1 | 31.5 | 36.6 | 42.9 | 44.7 | 45.6 | 46.6 | 46.8 | 46.4 | 46.4 | 47.5 |
| SDPO | 2 | 31.5 | 39.9 | 42.4 | 45.4 | 46.0 | 48.3 | 48.9 | 48.5 | 48.7 | 48.7 |
| GRPO | 42 | 29.4 | 28.8 | 33.6 | 34.2 | 37.2 | 37.6 | 41.0 | 41.4 | 41.6 | 42.8 |
| GRPO | 1 | 29.4 | 29.4 | 30.7 | 34.7 | 34.5 | 38.6 | 39.7 | 40.1 | 43.1 | 42.4 |
| GRPO | 2 | 29.4 | 30.3 | 33.4 | 35.1 | 37.2 | 39.5 | 38.7 | 39.1 | 41.0 | 41.0 |

### Step 0

At step 0 both methods evaluate the untrained model on identical prompts, so the difference between 31.5 and 29.4 is not an effect of the method. The run seed does not reach vLLM's sampling seed. Step 0 is therefore the same in all three seeds of a method, shown without a band in the graph, and differs between the two scripts only through the samples they draw.

Step-0 validation repeated with four vLLM sampling seeds per script:

| vLLM seed offset | SDPO script | GRPO script |
|---|---|---|
| 0 (the runs above) | 31.5 | 29.4 |
| 100 | 30.0 | 30.9 |
| 200 | 28.4 | 30.2 |
| 300 | 28.4 | 29.4 |
| Mean ± standard deviation | 29.6 ± 1.5 | 30.0 ± 0.7 |

Both scripts start from about 30%, and one validation carries about 1 point of sampling noise. The seed offset was set with a patch that is not part of this project.

### Reproducing

SDPO, one run per seed, from `research/sdpo` (about 13 hours on 8 GPUs):

```bash
uv run --locked --no-sync python run_sdpo.py --config configs/sdpo_livecodebench_8B.yaml sdpo.seed=42
```

GRPO baseline, one run per seed, also from `research/sdpo` (about 4 hours on 8 GPUs):

```bash
uv run --locked --no-sync python ../../examples/run_grpo.py --config configs/grpo_livecodebench_8B.yaml grpo.seed=42
```

Both configs validate at step 0 and then every 5 steps. The reported number is the `Accuracy` line of each validation: the share of the 131 × 4 validation samples that pass all tests of their problem. "Best up to step 90" is the highest validation of a run from step 5 to step 90.
