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
| Entry point | `research/sdpo/run_sdpo.py` |
| Configs | `research/sdpo/configs/` |

The project relies on a few generic hooks in core `nemo_rl`:

- `Policy.get_logits_at_indices`: evaluate the logits at caller-given token ids, optionally with the full-vocabulary logsumexp (`return_logsumexp`). Automodel backend only; not supported with context parallelism.
- `Policy.get_reference_policy_logits_at_indices`: the same forward under the frozen reference weights.
- `prepare_loss_input`: full-vocabulary top-k log-probs for losses that set `full_vocab_topk_logprobs` (the K+1 tail buckets), and current log-probs for distillation losses that need them.
- Native vLLM rollouts take a per-call sampling profile (`sampling_params`), which `validate()` uses for the validation sampling settings.
- The LiveCodeBench v6 dataset, processor and environment (`livecodebench_v6`, `livecodebench_processor`, `livecodebench`).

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

Any config value can be overridden on the command line, for example `sdpo.max_num_steps=20 logger.wandb_enabled=true`.

## Configs

| Config | Task | Model | Notes |
|---|---|---|---|
| `sdpo_livecodebench_8B.yaml` | LiveCodeBench v6 | Qwen3-8B | Follows the paper's hyperparameter table for the rich-feedback setting. |
| `grpo_livecodebench_8B.yaml` | LiveCodeBench v6 | Qwen3-8B | GRPO baseline with the paper's GRPO settings. Run from the repository root with `examples/run_grpo.py`. |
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

Reproduction results are not included yet.
