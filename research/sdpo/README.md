# SDPO: Self-Distillation Policy Optimization

This project implements SDPO from [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802) (Hübotter et al., 2026) on NeMo RL, together with the SDPO+GRPO hybrid from the same paper.

For foundational GRPO concepts (rollout groups, clipped policy gradients), see the [GRPO guide](../../docs/guides/grpo.md). SDPO keeps the GRPO rollout phase and replaces the scalar group-relative advantage with a logit-level distillation target.

## How It Works

The same policy plays two roles. As the *student* it answers the question `x`. As the *self-teacher* it sees `x` plus feedback `f` on that answer and re-scores the answer token by token. The loss distills the teacher into the student:

```
L(θ) = Σ_t KL( π_θ(· | x, y_<t)  ‖  stopgrad π_θ(· | x, f, y_<t) )
```

Each training step:

1. **Rollout**: sample `sdpo.num_generations_per_prompt` responses per prompt with vLLM and score them with the environment.
2. **Teacher prompt**: for each rollout build the reprompted input (`build_sdpo_teacher_data`). The feedback is a successful rollout from the same group, the environment's textual output for a failed rollout, or both (`sdpo.feedback_source`). Rollouts with no feedback are excluded from the loss.
3. **Teacher log-probs**: take the student's top-K token ids at every response position and evaluate the teacher at those ids (`sdpo.topk_source: "student"`). With `sdpo.teacher_regularization: "trust_region"` the teacher is mixed with the frozen initial policy (paper A.2).
4. **Train**: top-K KL with a tail bucket on both sides (`loss_fn.tail_mode: "k_plus_one"`, paper A.3), optionally with clipped rollout importance weights.

The hybrid (`SDPOHybridLossFn`) adds the clipped policy-gradient loss: `grpo_weight · L_GRPO + (1 − grpo_weight) · L_SDPO`.

## Components

| Component | Path |
|---|---|
| Training loop, teacher prompt construction, top-K alignment | `research/sdpo/sdpo/algorithms/sdpo.py` |
| `SDPOLossFn`, `SDPOHybridLossFn` | `research/sdpo/sdpo/algorithms/loss.py` |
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
| `sdpo_grpo_hybrid_livecodebench_8B.yaml` | LiveCodeBench v6 | Qwen3-8B | Hybrid with `grpo_weight: 0.9`. |
| `grpo_livecodebench_8B.yaml` | LiveCodeBench v6 | Qwen3-8B | GRPO baseline with the paper's GRPO settings. Run from the repository root with `examples/run_grpo.py`. |
| `sdpo_gsm8k_1B.yaml` | GSM8K | Qwen2.5-1.5B-Instruct | Small example. Not a paper setting: unregularized teacher, legacy tail. |
| `sdpo_grpo_hybrid_gsm8k_1B.yaml` | GSM8K | Qwen2.5-1.5B-Instruct | Small hybrid example. Not a paper setting. |

Main `sdpo.*` keys:

| Key | Meaning |
|---|---|
| `success_reward_threshold` | Reward at or above which a rollout counts as solved. |
| `feedback_source` | `peer_rollout` (default), `env_feedback` or `combined`. |
| `dont_reprompt_on_self_success` | `true` (default): a rollout never gets its own response as the solution; a group's only success gets no teacher. |
| `env_feedback_only_without_solution` | With `combined`: `true` gives a failed rollout the environment output only when its group has no solution (reference implementation). `false` (default) gives both. |
| `shuffle_rollouts_across_prompts` | `true` shuffles the step's rollouts before they are split into mini-batches, so each update mixes several questions. `false` (default) keeps one question per update. |
| `refresh_teacher_every_update` | `true` recomputes the student top-K indices and the teacher targets before every optimizer update, from the weights at that point. `false` (default) computes them once per rollout step. |
| `topk_logits_k`, `topk_source` | K, and whether the ids come from the `teacher` (default) or the `student` (paper). |
| `teacher_regularization`, `teacher_mix_coef` | `none` (default) or `trust_region`, and the weight of the current policy in the mix (paper: 0.01). |
| `max_reprompt_len` | Token limit of the teacher prompt. |

Main `loss_fn.*` keys: `kl_type` (`reverse`, `forward`, `js`, `mixed`), `tail_mode` (`legacy` or `k_plus_one`), `rollout_importance_sampling_clip`, `reference_policy_kl_penalty`, `loss_agg_mode` (`token-mean`, or `seq-mean-token-mean` as in the reference implementation: token mean per rollout, then mean over the mini-batch).

## Differences From the Paper

- The EMA teacher is not implemented. The trust-region teacher is used instead.
- The trust-region teacher uses the policy weights from the start of the rollout step, and its mixed log-probs are not renormalized. Both effects vanish as `teacher_mix_coef` goes to 0.
- The hybrid mixes the two losses, not the two advantages. The expected gradient is the same apart from PPO clipping.
- The teacher's logits and the student's top-K ids are computed once per rollout step. The reference implementation recomputes them at every mini-batch.
- One mini-batch holds the 8 rollouts of one question. In the reference implementation it holds 2 rollouts of each of 4 questions.

## Tests

```bash
cd research/sdpo
uv run --locked --group test pytest tests/unit
bash tests/functional/sdpo.sh   # 2 training steps on GSM8K, needs 1 GPU
```

## Results

Reproduction results are not included yet.
