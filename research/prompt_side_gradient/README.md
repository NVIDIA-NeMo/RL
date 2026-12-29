# Prompt-Side Gradient: a Policy Update That Prefills a Shared Prompt Once

In GRPO every prompt is answered several times, and with long prompts most training tokens are prompt tokens that the ordinary update runs forward and backward once per response. The loss sits on response tokens only, so the parameter gradient is the sum of two terms:

- a **response-side** term, in which the prompt's attention keys and values are constants;
- a **prompt-side** term, the path from the loss through the prompt's keys and values into the prompt's own computation.

This project adds a policy update for the Automodel backend that computes the two terms separately, and lets you choose how much of the prompt-side term to compute:

1. **Prefill.** The tokens that all rows of a microbatch share are run once without a graph. Their keys and values are kept.
2. **Replay.** The remaining tokens of every row are run with a graph against the kept keys and values. The backward pass gives the response-side term and the gradient of the loss with respect to every prompt key and value.
3. **Prompt backward** (optional). The shared prompt is run again with a graph, and the gradients of step 2 are fed into its keys and values.

`policy.prompt_gradient.mode` selects step 3:

| mode | prompt backward | gradient |
|---|---|---|
| `exact` | on every prompt position | that of the ordinary update |
| `detached` | none | response-side term only |
| `sparse` | on selected positions | response-side term plus the part of the prompt-side term that flows through the selected positions |

In `sparse` mode the selected positions are the first `num_leading_positions`, the last `num_trailing_positions`, and the `block_fraction` of `block_size`-position blocks with the largest squared key and value gradient. Only those positions are recomputed, as queries against the kept keys and values, so the cost of step 3 is in proportion to their number.

## Status

This is an experimental port. Read this section before relying on it.

- **Verified by unit tests only.** `tests/unit` checks on small random Qwen2 and Qwen3 models that the gradient of each mode equals that of full-sequence passes (double precision, with and without gradient checkpointing), that in bf16 on a GPU it stays close to them (cosine above 0.99), and that `exact` mode reproduces the gradient, loss and metrics of the ordinary Automodel microbatch loop with the NLL and clipped policy-gradient losses.
- **Not run end to end in NeMo RL.** The functional test `tests/functional/grpo_shared_prompt.sh` and the driver `run_grpo.py` have not been executed. No training run, speed or memory measurement was made with this port.
- **The results below come from a prototype of the same update in another framework**, not from this directory. They motivate the project and cannot be reproduced from it yet.
- **Untested with more than one data-parallel rank.** FSDP runs collectives in every forward and backward pass, and this update makes two or three passes per microbatch.

## Usage

```bash
cd research/prompt_side_gradient
uv sync --locked --inexact --group test
uv run --locked --no-sync python run_grpo.py --config configs/grpo_math_1B_shared_prompt.yaml
```

`run_grpo.py` registers the environment of the project's policy worker and then runs the core `examples/run_grpo.py` with the same command line. The config turns the update on:

```yaml
policy:
  worker_extension_cls_fqn: prompt_side_gradient.worker_extension.SharedPromptPolicyWorker
  train_micro_batch_size: ${grpo.num_generations_per_prompt}
  prompt_gradient:
    mode: exact  # or detached, or sparse with the selection below
    num_leading_positions: 0
    num_trailing_positions: 0
    block_fraction: 0.0
    block_size: 256
```

The prompt that is prefilled once is the longest run of leading tokens that all rows of a microbatch share and that ends ahead of the first trained token. Set `train_micro_batch_size` so that a microbatch holds the responses of one prompt. Rows of different prompts in one microbatch are still trained correctly, but share only their common leading tokens, such as the chat template's header.

Evaluation and log-probability passes are those of the base worker.

### Requirements

The worker rejects what the update does not support:

- model types other than `qwen2` and `qwen3` in their Hugging Face implementation, which NeMo RL uses for them by default;
- the `eager` attention implementation;
- sequence packing, context, tensor and pipeline parallelism, multimodal inputs, draft co-training;
- losses that do not take next-token log-probabilities (the clipped policy-gradient and NLL losses do).

## Results of the prototype

The numbers in this section were measured with a prototype of this update inside [verl](https://github.com/verl-project/verl), on the long-context GRPO recipe of [GoLongRL](https://arxiv.org/abs/2605.19577): Qwen3-4B-Thinking, full-parameter training, prompts of 8K to 64K tokens, 64 prompts x 8 responses per step, bf16 autocast, 16 GB300 GPUs. The score in the table is MRCR (up to 128K tokens, 1503 samples) of the GoLongRL evaluation suite; the base model scores 37.2 and the released GoLongRL checkpoint 64.6. A paired difference between two checkpoints has a standard error of about 1.0 to 1.2 points.

| prompt backward | positions | step 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| `exact`, seed 42 | 100% | 48.4 | 58.7 | 66.8 | 69.6 | 72.4 | 74.4 |
| `detached`, seed 42 | 0% | 41.8 | 50.7 | 51.5 | 56.8 | 58.3 | 56.6 |
| `sparse`: last 32 | 32 tokens | 43.5 | 50.8 | 50.6 | 51.8 | 55.5 | |
| `sparse`: first 32, last 256, 4 blocks | about 2% | 43.1 | 51.0 | | | | |
| `sparse`: first 32, last 256, 25% of blocks | about 27% | 44.8 | 55.1 | 58.8 | 65.7 | | |
| `exact`, seed 43 | 100% | 45.8 | 54.9 | 60.2 | 66.8 | | |
| `detached`, seed 43 | 0% | 42.7 | 47.7 | 51.0 | | | |

Empty cells are checkpoints that were not trained or evaluated.

What the runs show:

- **On MRCR the prompt-side term is not dispensable.** `exact` is ahead of `detached` at every checkpoint of both seeds, by 6.7 / 8.0 / 15.3 / 12.7 / 14.2 / 17.8 points at steps 50 to 300 for seed 42 and by 3.1 / 7.2 / 9.3 points at steps 50 to 150 for seed 43. The gap is larger on longer documents: at step 300, +10.9 points at 4K-8K tokens, +27.1 at 32K-64K and +16.4 at 64K-128K. At step 300 `exact` is 9.8 points above the released GoLongRL checkpoint and `detached` 8.0 below it.
- **`detached` still learns, more slowly, and levels off.** It reaches at step 250 what `exact` reaches at step 100, and does not improve from step 200 to step 300.
- **A backward pass on few prompt positions does not help.** The last 32 tokens alone are within noise of `detached` or below it at all five checkpoints, and about 2% of the positions score the same as `detached` at step 100 (51.0 against 50.7, `exact` 58.7).
- **A backward pass on about a quarter of the prompt recovers part of the gap**: 46% / 55% / 48% / 70% of the seed-42 gap at steps 50 to 200. This is one seed and one selection rule.
- **How close a cheaper gradient is to the exact one does not predict how well it trains.** Measured offline on the same data, the `detached` gradient has a cosine of 0.63 to 0.80 with the exact one and a first-32-last-256 selection 0.92 to 0.93, yet the 2% selection, which contains it, trained no better than `detached` up to step 100, where that run was stopped.
- **LongBench-v2 does not show this ordering.** On its 503 questions, evaluated at step 300 of seed 42 only, `exact` scores 42.9 and `detached` 47.1 (paired difference -4.2 with a standard error of 1.8); the base model scores 41.4 and the released GoLongRL checkpoint 43.5. The advantage of the prompt-side term is shown on MRCR, not on this benchmark.

Limits of this evidence: one model size, one benchmark on which `exact` is ahead and one on which it is not, two seeds of which the second stops at step 150 to 200, and no explanation yet of why a gradient close to the exact one in cosine trains so much worse.

In the prototype the update itself took 58 to 63 s per step in `detached` and `sparse` mode against 65 to 80 s in `exact` mode, of steps of 330 to 440 s that generation dominates, and peak memory was 104 GB against 130 GB.

## Testing

```bash
cd research/prompt_side_gradient
uv sync --locked --inexact --group test
uv run --no-sync pytest tests/unit
bash tests/functional/grpo_shared_prompt.sh  # needs one GPU; not run yet, see Status
```
