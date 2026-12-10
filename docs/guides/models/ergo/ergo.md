# Ergo GRPO with AutoModel

This guide covers GRPO for Amazon Ergo (`Amazon-FMR/Ergo-bf16`), a 64-layer MoE
with 256 routed experts (top-8), a 262,144-token vocabulary, and about 2.2 TB of
BF16 weights, with NeMo AutoModel training on GB200. Two generation setups run
the same synchronous, colocated GRPO experiment on 64 nodes:

- **SGLang BF16, synchronous.** Colocated training and SGLang generation.
- **vLLM BF16, synchronous, with Router Replay (R3).** The same run with SGLang
  swapped for vLLM. vLLM returns the experts it routed each token to, and the
  trainer replays them, so train/serve routing differences no longer show up as
  log-probability mismatch.

Recipes for both setups are in this branch, and both appear in the
[reference results](#reference-results).

> [!IMPORTANT]
> This is an early-access integration. Ergo SGLang support comes from the open
> [sgl-project/sglang#54467](https://github.com/sgl-project/sglang/pull/54467),
> and vLLM support from the open
> [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117).
> AutoModel's Ergo model comes from
> [NVIDIA-NeMo/Automodel#5038](https://github.com/NVIDIA-NeMo/Automodel/pull/5038);
> Router Replay for Ergo also needs the open
> [NVIDIA-NeMo/Automodel#5165](https://github.com/NVIDIA-NeMo/Automodel/pull/5165).

## Support Status

| Stage | SGLang BF16, sync | vLLM BF16, sync + R3 |
| --- | --- | --- |
| Functionally ready | 4-layer view and full 64-layer training, chunked expert refit, timed checkpoint save, and optimizer resume across 2 h allocation windows | Same, plus routed-expert capture in vLLM and replay in the AutoModel policy |
| Reference training | 100 GRPO steps and 11 AIME evaluations including a step-0 baseline (results below) | 92 GRPO steps and 10 AIME evaluations including the shared step-0 baseline (results below) |
| Broader convergence validation | Not established: one seed, 100 steps | Not established: one seed, 92 steps |

## What's Supported

| Capability | SGLang BF16, sync | vLLM BF16, sync + R3 |
| --- | --- | --- |
| Modality / algorithm | Text, GRPO | Same |
| Training | AutoModel; FSDP2, EP64 with the HybridEP dispatcher in 16-node rack segments, experts FSDP-sharded 4 ways across segments; activation checkpointing; MoE blocks resharded after forward | Same, with Router Replay: the policy's MoE gates replay vLLM's top-8 experts in the log-probability and training forwards |
| Generation | SGLang, TP32 / EP32 engines (8 nodes per engine, 8 engines); all-reduce expert parallelism | vLLM, TP32 / EP32 engines (8 nodes per engine, 8 engines); BF16 experts on the Triton MoE backend; prefix caching on (required by R3); returns each token's routed experts |
| Placement | Colocated; 64 nodes × 4 GB200 GPUs = 256 GPUs | Same |
| Serving precision | BF16; refit is a BF16 copy streamed 8 experts at a time | BF16; vLLM sleeps between rollouts with its weights backed up to host memory |
| Training precision | FP32 parameters and optimizer state (`torch.optim.AdamW`), BF16 compute | Same |
| Sequence limits | 3,072 response tokens, 4,096 total tokens, up to 1,024 prompt tokens | Same |

## Build Environment

| Component | Requirement |
| --- | --- |
| AutoModel | `NVIDIA-NeMo/Automodel` with Ergo ([NVIDIA-NeMo/Automodel#5038](https://github.com/NVIDIA-NeMo/Automodel/pull/5038)); this branch's submodule. Router Replay also needs [NVIDIA-NeMo/Automodel#5165](https://github.com/NVIDIA-NeMo/Automodel/pull/5165): without it, Ergo ignores `moe_overrides`, builds no replay hooks, and NeMo RL stops with `policy.router_replay.enabled but the model has no RouterReplay gates` |
| SGLang | [sgl-project/sglang#54467](https://github.com/sgl-project/sglang/pull/54467) and `sglang-kernel==0.4.11` (the `sglang` extra) |
| vLLM | A source build of [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117). The PR changes the `fused_qk_norm_rope` CUDA kernel that Ergo attention uses, so a precompiled vLLM wheel is not enough. It requires `torch==2.14.0` and FlashInfer `0.7.6` |
| Hardware | GB200 NVL72; the 64-node recipes need Slurm `--segment=16` so each 64-GPU EP group stays inside one rack |

Two notes for vLLM builds:

- Building vLLM on a node without a GPU driver leaves its CUDA extensions without
  a `libcuda.so.1` dependency; loading them then fails with
  `undefined symbol: cuTensorMapEncodeTiled`. Build on a GPU node, or add the
  dependency to the built `.so` files (`patchelf --add-needed libcuda.so.1`).
- Install the PR wheel and its new dependencies without dependency resolution
  (`--no-deps`). Resolving downgrades the container's cuBLAS, cuDNN and
  NVSHMEM. FlashInfer's `flashinfer-cubin==0.7.6` is published on FlashInfer's
  own index, not PyPI.

## Get Weights and Data

Use the `Amazon-FMR/Ergo-bf16` checkpoint (`model_type: ergo`) for both
training and serving; set `policy.model_name` to it. SGLang and vLLM start from
`load_format: dummy`, and the first refit supplies every weight, so the 2.2 TB
checkpoint is read only by the training workers.

For bring-up, [`tools/ergo/make_layer_view.py`](../../../../tools/ergo/make_layer_view.py)
builds a view of the first 4 layers (1 dense and 3 MoE blocks with all 256
experts): a `config.json` with `num_hidden_layers: 4` plus symlinks to the
original shards. Mount the original checkpoint directory in the container at the
same path so the symlinks resolve. The 4-layer view is not a coherent model, so
its rewards are 0; it checks plumbing and train/serve log-probability agreement.

| Dataset | Use |
| --- | --- |
| `DAPOMath17K` | Training |
| `DAPOMathAIME2024` | Validation: 256 of the 960 rows (30 problems × 32), one response per row |

## Example Recipes

| Recipe | Purpose |
| --- | --- |
| [4-layer 2-node SGLang](../../../../examples/configs/recipes/llm/grpo-ergo-4layer-2n4g-automodel-sglang.yaml) | Colocated SGLang plumbing check on the 4-layer view. |
| [4-layer 2-node SGLang, HybridEP](../../../../examples/configs/recipes/llm/grpo-ergo-4layer-2n4g-automodel-sglang-hybridep.yaml) | Same, with the HybridEP training dispatcher inside one rack. |
| [4-layer 2-node vLLM, R3](../../../../examples/configs/recipes/llm/grpo-ergo-4layer-2n4g-automodel-vllm-r3.yaml) | Colocated vLLM (TP4 / EP4) with Router Replay on the 4-layer view. |
| [32-node GB200 SGLang](../../../../examples/configs/recipes/llm/grpo-ergo-32n4g-gb200-automodel-sglang.yaml) | Does not fit: runs out of memory in the first training step. |
| [64-node GB200 SGLang](../../../../examples/configs/recipes/llm/grpo-ergo-64n4g-gb200-automodel-sglang.yaml) | The SGLang BF16 sync reference experiment below. |
| [64-node GB200 vLLM, R3](../../../../examples/configs/recipes/llm/grpo-ergo-64n4g-gb200-automodel-vllm-r3.yaml) | The vLLM BF16 sync experiment with Router Replay below: the 64-node SGLang recipe with generation swapped for vLLM. |

### Reference recipe settings

| Setting | SGLang BF16, sync | vLLM BF16, sync + R3 |
| --- | --- | --- |
| Rollout batch | 32 prompts × 8 responses = 256 trajectories per step | Same |
| Training batch | Global 256, microbatch 1 | Same |
| Optimizer | `torch.optim.AdamW`, LR `1e-6`, weight decay `0.1`, betas `(0.9, 0.95)` | Same |
| Schedule | 5 steps of linear warmup (from 1% of LR), then constant | Same |
| Loss | Reference KL 0; clip 0.2 / 0.28; truncated importance sampling ratio 2; sequence-level loss | Same |
| Log-probabilities | Computed in 1,024-token chunks (`policy.logprob_chunk_size`) to bound the FP32 logits of the 262k vocabulary | Same |
| Sampling | Temperature 1, top-p 1 | Same |
| Validation | Every 10 steps; the step-0 baseline comes from a separate evaluation-only job with the same settings | Every 10 steps |
| Training memory | `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,garbage_collection_threshold:0.8,per_process_memory_fraction:0.88` on the policy workers | Same |
| Generation memory | SGLang `mem_fraction_static: 0.6` | vLLM `gpu_memory_utilization: 0.6` |
| Router Replay | Not available with SGLang | `policy.router_replay.enabled: true`, `vllm_cfg.enable_prefix_caching: true`; sequence packing, context parallelism and sequence parallelism off (see the [Router Replay guide](../../router-replay.md)) |
| Checkpointing | Saved before each job's time limit and resumed by the next job | Same |

### Launch

[`tools/ergo/launch_slurm.sh`](../../../../tools/ergo/launch_slurm.sh)
submits self-ending jobs through `ray.sub`. It mounts this checkout's `nemo_rl`
tree into the container, requests 16-node segments for the full-model modes,
and sets `checkpointing.checkpoint_must_save_by` to the job time limit minus
`SAVE_MARGIN_MIN` (default 15 minutes; `SAVE_BY_OVERRIDE` sets it directly).
`CHAIN=N` submits N jobs that each start after the previous one exits cleanly:

```bash
ACCOUNT=<slurm-account> CONTAINER=<nemo-rl-image.sqsh> WORKDIR=<shared-dir> \
SECRETS_FILE=<file exporting WANDB_API_KEY> \
QOS_OVERRIDE=<qos> TIME_OVERRIDE=02:00:00 CHAIN=3 \
DATA_MOUNTS=<checkpoint-dir>:<checkpoint-dir> \
EXTRA_OVERRIDES='policy.model_name=<Ergo-bf16-dir>' \
bash tools/ergo/launch_slurm.sh full64
```

Use `full64-vllm-r3` for the vLLM Router Replay recipe (with a container that
includes vllm-project/vllm#71117 and an AutoModel with
NVIDIA-NeMo/Automodel#5165), and `tiny`, `tiny-hep` or `tiny-vllm-r3` with
`policy.model_name=<4-layer-view>` for the 4-layer recipes. Each
full-model mode keeps checkpoints in `$WORKDIR/checkpoints/ergo-<mode>`, resumes
from the latest one, and logs every job of the chain to one W&B run.

## Reference Results

Both experiments use the same 64-node training layout, data, loss, schedule and
validation; only the generation engine differs. Each is a chain of jobs (2 h,
and one 4 h job for vLLM), and each job resumes from the previous job's
checkpoint. They log to W&B project
`nvidia/GRPO-Ergo`:

- **SGLang BF16, sync:** run
  [`ergo-full64-20261204-023536`](https://wandb.ai/nvidia/GRPO-Ergo/runs/ergo-full64-20261204-023536),
  100 steps.
- **vLLM BF16, sync, R3:** run
  [`ergo-full64-vllm-r3-20261207-202234`](https://wandb.ai/nvidia/GRPO-Ergo/runs/ergo-full64-vllm-r3-20261207-202234),
  92 steps.

Both experiments start from the same untrained checkpoint, so they share one
step-0 AIME point from a separate evaluation-only job
(`grpo.val_at_start=true`, `grpo.max_num_steps=0`), logged to its own W&B run.

![Nine panels comparing the SGLang BF16 sync and vLLM BF16 sync Router Replay experiments: AIME evaluation and length, generation KL, policy KL, approximate entropy, training response length, loss, reward, and truncation.](results/ergo-nine-panels.png)

| Measurement | SGLang BF16, sync | vLLM BF16, sync + R3 |
| --- | --- | --- |
| AIME 2024 accuracy, step 0 (untrained) | 28.12% | 28.12% (shared baseline) |
| AIME 2024 accuracy, steps 10 / 20 / 30 / 40 / 50 | 29.30% / 33.20% / 38.28% / 39.45% / 46.09% | 31.25% / 33.20% / 38.67% / 38.67% / 44.14% |
| AIME 2024 accuracy, steps 60 / 70 / 80 / 90 / 100 | 52.73% / 56.64% / **60.16%** / 58.20% / 58.59% | 47.66% / 49.22% / 57.42% / **60.16%** / not reached |
| AIME mean response length, step 0 → 90 | 2,701 → 2,059 tokens (2,034 at step 100) | 2,701 → 2,092 tokens |
| Training reward, mean of steps 1–10 → last 10 steps | 0.459 → 0.723 (steps 91–100) | 0.463 → 0.720 (steps 83–92) |
| Training truncation, step 1 → mean of last 10 steps | 48.0% → 20.4% | 46.5% → 20.4% |
| Generation KL, steps 1–10 → last 10 steps | 0.0327 → 0.0063 | 0.0020 → 0.0014 |
| Policy KL, median (steps above 10³) | 0.36 (8 of 100) | 0.024 (3 of 92) |
| Step time, median without validation | 249 s on 256 GPUs | 290 s on 256 GPUs |

In both experiments AIME accuracy rises from 28.1% before training, training
reward trends up, and responses get shorter and fewer are truncated. The two
track each other closely: training reward, training response length and
truncation nearly overlap, and both reach 60.16% AIME, SGLang at step 80 and
vLLM at step 90. The vLLM run's AIME lags by 5–7 points at steps 60 and 70,
within the noise of a single 256-row evaluation, and SGLang holds about 58–59%
through step 100. With a 0/1 math-verify reward, training reward equals training
accuracy on the sampled prompts. These are early results: one seed each, and
each AIME point is one response for each of 256 rows, so single evaluations are
noisy.

How to read the panels:

- **Generation KL** is the logged generation/training log-probability
  discrepancy, not a reference-policy KL loss. With SGLang it starts at about
  0.033, roughly 30× Inkling 2 Small's SGLang BF16 run (0.0011), and falls to
  about 0.006 by step 100. Most of the starting gap is MoE routing: the trainer
  and the engine pick a different top-8 for some tokens, and the flips compound
  over 64 layers. With Router Replay the trainer uses vLLM's experts, and
  generation KL stays at 0.0012–0.0023 for all 92 steps.
- **Policy KL** is the same train/serve comparison computed in the other
  direction, with an exponential that is not clamped: a single token whose
  engine log-probability is 15 nats above the trainer's contributes about
  e¹⁵ ≈ 3 × 10⁶. Its spikes are single tokens, so it uses a logarithmic axis.
  R3 removes most of the large spikes (the largest value is 4.4 × 10³, against
  1.1 × 10⁷ with SGLang). Truncated importance sampling (ratio 2) bounds the
  weight of such tokens in the loss.
- **Approximate entropy** falls steadily with R3 (0.27 → about 0.12 by step
  92), while the SGLang run rises to about 0.35 near step 40 before falling.
- **Training loss** is sequence-level and hovers around zero, as expected for
  GRPO's centered advantages.

### Step Timing

![Two panels: per-step wall time with validation steps marked, and AIME validation time at each evaluation, for both experiments.](results/ergo-step-time.png)

| Median step time | SGLang BF16, sync | vLLM BF16, sync + R3 |
| --- | --- | --- |
| Steps without validation | 249 s | 290 s |
| Steps with AIME validation (every 10th) | 464 s (511–524 s for steps 60 and 80, the first steps after resuming; 611–625 s for steps 50 and 100, which also save the periodic checkpoint) | 536 s (601 s for step 20, the first step after resuming; 697 s for step 50, which also saves the periodic checkpoint) |
| AIME validation alone | 122 s (117–131 s) | 110 s (108–114 s) |
| Last step of each job, which saves before the time limit | 360–415 s | 410–460 s |
| Steps per job | 17–21 per 2 h job | 17–19 per 2 h job; 39 in the 4 h job |

With vLLM, the step after each validation is shorter (160–200 s), and the
validation step longer, by about the same amount, so part of that step's work
is counted in the validation step. Each job spends roughly 15–20 minutes
starting Ray, loading the model and preparing the generation engines, and about
3 minutes saving and shutting down.

All values are raw and unsmoothed, indexed by `nemo_rl/step`; where a resumed
job repeated steps, the later job's values are used. Download the
[SVG](results/ergo-nine-panels.svg), the
[step-timing SVG](results/ergo-step-time.svg), or the
[selected metric data](results/ergo.json). Rebuild both figures with:

```bash
uv run docs/guides/models/ergo/results/plot.py
```

## vLLM Notes

- **Routed-expert capture.** NeMo RL patches vLLM's MoE runner to record each
  token's top-k experts. The vLLM in vllm-project/vllm#71117 reaches the
  monolithic-kernel branch through an `elif`, which the patch also matches
  ([`patches.py`](../../../../nemo_rl/models/generation/vllm/patches.py)).
- **Refit keeps CUDA graphs valid.** NeMo RL patches Ergo's vLLM residual
  coefficients to refresh in place on refit, so decode CUDA graphs stay valid.
- **4-layer check.** On the 4-layer view, the R3 recipe gives generation KL of
  about 0.0004, against about 0.002 without R3.

## Known Issues and Scope

- **32 nodes does not fit** training: the FP32 parameters, gradients and Adam
  state (~17.6 TB) leave too little memory at 128 GPUs. **48 nodes cannot
  shard**: EP must divide the 256 experts, so experts are FSDP-sharded over a
  power-of-two number of EP groups, and 3 groups do not divide the 8192-wide
  per-expert tensors. Use 64 training nodes.
- **AutoModel's MoE default keeps every block's all-gathered weights until
  backward** (`reshard_after_forward: false`), 79 GiB/GPU at 64 nodes. The
  full-model recipes set `policy.automodel_cfg.moe_parallelizer.reshard_after_forward: true`.
- **The caching allocator can starve NCCL.** With resharding, the first
  training step allocated 27.5 GiB but reserved 169 GiB, and NCCL failed to
  allocate outside the cache (`ncclUnhandledCudaError`). The 64-node recipe caps
  the policy's cache at 88% of the GPU and starts returning cached blocks at 80%
  of that.
- **TE `FusedAdam` with master weights does not work while experts are
  FSDP-sharded.** With optimizer-held FP32 masters, NeMo RL loads BF16
  parameters, and AutoModel's MoE parallelizer wraps each experts module whole
  when experts are FSDP-sharded, putting BF16 expert projections and Ergo's FP32
  expert output scales in one FSDP unit. FSDP rejects that unit. The recipes
  use `torch.optim.AdamW` (FP32 parameters, ~70 GB/GPU of training state instead
  of ~43 GB). Fixing it needs AutoModel to split that unit by dtype.
- **The torch MoE dispatcher does not scale to EP64 at 4,096 tokens.** It
  all-gathers every EP rank's tokens and all-reduces the expert output, about
  6.5 GiB per tensor per MoE layer at EP8 and about 54 GiB at EP64. Use HybridEP.
- **HybridEP must stay inside one NVL72 rack.** Its inter-rack RDMA path
  failed for Inkling 2 Small, so EP groups larger than 64 GPUs (for example
  EP256, which would avoid expert FSDP sharding) are untested.
- **Router Replay is vLLM-only.** SGLang can return routed experts for Ergo,
  but NeMo RL's SGLang worker does not request or forward them yet, so the
  SGLang recipe runs without R3 and starts at about 0.03 generation KL.
- **vLLM needs `vllm_kwargs.moe_backend: triton`** for BF16 experts on
  Blackwell. vLLM otherwise selects FlashInfer's TRT-LLM BF16 MoE, which has no
  hook for Ergo's per-expert output norm.
- **SGLang Ergo requires `ep_size == tp_size`**, and TP16 engines run out of
  memory at the first refit next to the policy; the 64-node recipe uses TP32
  engines. DeepEP all-to-all fails under NeMo RL, so engines use all-reduce
  expert parallelism (`moe_a2a_backend: none`).
- **Ergo checkpoints are saved synchronously** (about 2.5 minutes for 13 TB),
  and resume loads the optimizer through host memory
  (`automodel_cfg.checkpoint.resume_on_cpu: true`).
- **SGLang and vLLM support are unmerged PRs**, and convergence across seeds,
  longer runs and other hardware remains unverified.
