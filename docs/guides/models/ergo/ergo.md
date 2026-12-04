# Ergo GRPO with AutoModel

This guide covers GRPO for Amazon Ergo (`Amazon-FMR/Ergo-bf16`), a 64-layer MoE
with 256 routed experts (top-8), a 262,144-token vocabulary, and about 2.2 TB of
BF16 weights, with NeMo AutoModel training on GB200. Two generation setups were
attempted:

- **SGLang BF16, synchronous.** Colocated training and SGLang generation on 64
  nodes. This is the reference experiment below.
- **vLLM BF16, asynchronous.** Non-colocated training (64 nodes) and vLLM
  generation (16 nodes) with async GRPO. It runs end to end on the first 4
  layers of the model; the full model has not completed a training step yet.

Recipes for both setups are in this branch.

> [!IMPORTANT]
> This is an early-access integration. Ergo SGLang support comes from the open
> [sgl-project/sglang#54467](https://github.com/sgl-project/sglang/pull/54467),
> and vLLM support from the open
> [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117).
> AutoModel's Ergo model comes from
> [NVIDIA-NeMo/Automodel#5038](https://github.com/NVIDIA-NeMo/Automodel/pull/5038).

## Support Status

| Stage | SGLang BF16, sync | vLLM BF16, async |
| --- | --- | --- |
| Functionally ready | 4-layer view and full 64-layer training, chunked expert refit, timed checkpoint save, and optimizer resume across 2 h allocation windows | 4-layer view: async rollouts, in-flight NCCL refit, CUDA graphs kept valid across refits |
| Reference training | In progress: 56 GRPO steps and 6 AIME evaluations including a step-0 baseline (results below) | Not yet: the full-model layout has failed before its first optimizer step (see [Known Issues](#known-issues-and-scope)) |
| Broader convergence validation | Not established: one seed, under 60 steps, training–serving mismatch not yet reduced | Not started |

## What's Supported

| Capability | SGLang BF16, sync | vLLM BF16, async |
| --- | --- | --- |
| Modality / algorithm | Text, GRPO | Text, async GRPO (trajectory age ≤ 1 step, in-flight weight updates) |
| Training | AutoModel; FSDP2, EP64 with the HybridEP dispatcher in 16-node rack segments, experts FSDP-sharded 4 ways across segments; activation checkpointing; MoE blocks resharded after forward | Same |
| Generation | SGLang, TP32 / EP32 engines (8 nodes per engine, 8 engines); all-reduce expert parallelism | vLLM, TP32 / EP32 engines (8 nodes per engine, 2 engines); BF16 experts on the Triton MoE backend |
| Placement | Colocated; 64 nodes × 4 GB200 GPUs = 256 GPUs | Non-colocated; 64 training + 16 generation nodes × 4 GB200 GPUs = 320 GPUs |
| Serving precision | BF16; refit is a BF16 copy streamed 8 experts at a time | BF16; in-flight NCCL refit |
| Training precision | FP32 parameters and optimizer state (`torch.optim.AdamW`), BF16 compute | Same |
| Sequence limits | 3,072 response tokens, 4,096 total tokens, up to 1,024 prompt tokens | Same |

## Build Environment

| Component | Requirement |
| --- | --- |
| AutoModel | `NVIDIA-NeMo/Automodel` with Ergo ([NVIDIA-NeMo/Automodel#5038](https://github.com/NVIDIA-NeMo/Automodel/pull/5038)); this branch's submodule |
| SGLang | [sgl-project/sglang#54467](https://github.com/sgl-project/sglang/pull/54467) and `sglang-kernel==0.4.11` (the `sglang` extra) |
| vLLM | A source build of [vllm-project/vllm#71117](https://github.com/vllm-project/vllm/pull/71117). The PR changes the `fused_qk_norm_rope` CUDA kernel that Ergo attention uses, so a precompiled vLLM wheel is not enough. It requires `torch==2.14.0` and FlashInfer `0.7.6` |
| Hardware | GB200 NVL72; the 64- and 80-node recipes need Slurm `--segment=16` so each 64-GPU EP group stays inside one rack |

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
| [4-layer 3-node vLLM async](../../../../examples/configs/recipes/llm/grpo-ergo-4layer-3n4g-automodel-vllm-async.yaml) | Async GRPO plumbing check: 2 training nodes (EP8) and 1 vLLM node (TP4 / EP4). |
| [32-node GB200 SGLang](../../../../examples/configs/recipes/llm/grpo-ergo-32n4g-gb200-automodel-sglang.yaml) | Does not fit: runs out of memory in the first training step. |
| [64-node GB200 SGLang](../../../../examples/configs/recipes/llm/grpo-ergo-64n4g-gb200-automodel-sglang.yaml) | The SGLang BF16 sync reference experiment below. |
| [80-node GB200 vLLM async](../../../../examples/configs/recipes/llm/grpo-ergo-80n4g-gb200-automodel-vllm-async.yaml) | vLLM BF16 async layout (64 training + 16 generation nodes). Has not completed a full-model step. |

### Reference recipe settings

| Setting | SGLang BF16, sync | vLLM BF16, async |
| --- | --- | --- |
| Rollout batch | 32 prompts × 8 responses = 256 trajectories per step | Same |
| Training batch | Global 256, microbatch 1 | Same |
| Optimizer | `torch.optim.AdamW`, LR `1e-6`, weight decay `0.1`, betas `(0.9, 0.95)` | Same |
| Schedule | 5 steps of linear warmup (from 1% of LR), then constant | Same |
| Loss | Reference KL 0; clip 0.2 / 0.28; truncated importance sampling ratio 2; sequence-level loss | Reference KL 0; clip 0.2 / 0.28; truncated importance sampling ratio 2; token-level loss |
| Log-probabilities | Computed in 1,024-token chunks (`policy.logprob_chunk_size`) to bound the FP32 logits of the 262k vocabulary | Same |
| Sampling | Temperature 1, top-p 1 | Same |
| Validation | Every 10 steps; the step-0 baseline comes from a separate evaluation-only job with the same settings | Same |
| Training memory | `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,garbage_collection_threshold:0.8,per_process_memory_fraction:0.88` on the policy workers | `max_split_size_mb:512,per_process_memory_fraction:0.97` |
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

Use `full80-vllm-async` for the vLLM async recipe (with a container that
includes vllm-project/vllm#71117), and `tiny`, `tiny-hep` or `tiny-vllm-async`
with `policy.model_name=<4-layer-view>` for the 4-layer recipes. Each
full-model mode keeps checkpoints in `$WORKDIR/checkpoints/ergo-<mode>`, resumes
from the latest one, and logs every job of the chain to one W&B run.

## Reference Results

The SGLang BF16 sync experiment logs to the W&B run
[`ergo-full64-20261202-105903`](https://wandb.ai/nvidia/GRPO-Ergo/runs/ergo-full64-20261202-105903)
in project `nvidia/GRPO-Ergo`. That run also holds a few steps from earlier
attempts that failed before the current recipe; the plots below use only the
reference chain (three 2 h jobs so far: steps 1–19, 20–39 and 40–56, each
resumed from the previous job's checkpoint). The step-0 AIME point comes from a
separate evaluation-only job (`grpo.val_at_start=true`, `grpo.max_num_steps=0`)
on the untrained checkpoint, logged to its own W&B run.

![Nine panels for the SGLang BF16 sync experiment: AIME evaluation and length, generation KL, policy KL, approximate entropy, training response length, loss, reward, and truncation.](results/ergo-nine-panels.png)

| Measurement | SGLang BF16, sync |
| --- | --- |
| AIME 2024 accuracy, step 0 (untrained) | 28.12% |
| AIME 2024 accuracy, steps 10 / 20 / 30 / 40 | 30.47% / 33.20% / 34.38% / 34.77% |
| AIME 2024 accuracy, step 50 (latest evaluation) | **42.58%** |
| AIME mean response length, step 0 → 50 | 2,701 → 2,403 tokens |
| Training reward, mean of steps 1–10 → last 10 steps | 0.455 → 0.577 |
| Training truncation, step 1 → mean of last 10 steps | 50.8% → 38.4% |
| Generation KL, median (range) | 0.0307 (0.026–0.035) |
| Step time, median | 257 s on 256 GPUs |

AIME accuracy rises at every evaluation, from 28.1% before training to 42.6% at
step 50, and training reward trends up (0.455 mean over the first 10 steps,
0.577 over the last 10), while responses get shorter and fewer are truncated. With a 0/1 math-verify reward,
training reward equals training accuracy on the sampled prompts. These are
early results: 56 steps of one seed do not establish convergence, and each AIME
point is one response for each of 256 rows, so single evaluations are noisy.

How to read the panels:

- **Generation KL** is the logged generation/training log-probability
  discrepancy, not a reference-policy KL loss. At about 0.03 it is roughly 30×
  Inkling 2 Small's SGLang BF16 run (0.0011), although both serve BF16 weights.
  The likely cause is MoE routing: SGLang and the trainer pick different top-8
  experts for some tokens. Routing replay (R3) would remove that, but NeMo RL
  supports it only with vLLM generation.
- **Policy KL** is the same train/serve comparison computed in the other
  direction, with an exponential that is not clamped: a single token whose
  SGLang log-probability is 15 nats above the trainer's contributes about
  e¹⁵ ≈ 3 × 10⁶. Its median is 51 and it exceeds 10³ on 15 of 56 steps,
  so the mismatch has a heavy tail of individual tokens. It uses a logarithmic
  axis. Truncated importance sampling (ratio 2) bounds the weight of such tokens
  in the loss.
- **Training loss** is sequence-level and hovers around zero, as expected for
  GRPO's centered advantages.

### Step Timing

![Two panels: per-step wall time with validation steps marked, and AIME validation time at each evaluation.](results/ergo-step-time.png)

| Median step time | SGLang BF16, sync |
| --- | --- |
| Steps without validation | 257 s |
| Steps with AIME validation (every 10th) | 465 s (571 s and 525 s for steps 20 and 40, the first steps after resuming; 629 s for step 50, which also saves the periodic checkpoint) |
| AIME validation alone | 126 s (124–143 s) |
| Checkpoint save (weights + optimizer, 13 TB) | 154 s |
| Job start to first step after resume | about 17 min |

Each 2 h job runs about 17–20 steps: about 17 minutes go to starting Ray,
loading the model and capturing SGLang CUDA graphs, and the save and shutdown
take about 3 minutes. Steps 51–56 ran slower (300–380 s) than earlier steps
without validation; the cause has not been investigated.

All values are raw and unsmoothed, indexed by `nemo_rl/step`. Download the
[SVG](results/ergo-nine-panels.svg), the
[step-timing SVG](results/ergo-step-time.svg), or the
[selected metric data](results/ergo.json). Rebuild both figures with:

```bash
uv run docs/guides/models/ergo/results/plot.py
```

## vLLM BF16 Async Status

The 4-layer async recipe runs end to end on 3 nodes: generation KL
0.0019–0.0022, flat across refits, about 7 s per step and about 1 s per weight
sync. NeMo RL patches Ergo's vLLM residual coefficients to refresh in place on
refit, so decode CUDA graphs stay valid ([`patches.py`](../../../../nemo_rl/models/generation/vllm/patches.py)).

The full-model 80-node layout has hit three blockers, each fixed in the current
recipe; the fixed recipe has not run yet:

| Attempt | Failure | Change |
| --- | --- | --- |
| TE `FusedAdam` with FP32 master weights, EP64, torch dispatcher | FSDP rejected a mixed-dtype unit in the first forward: `FSDP expects uniform original parameter dtype but got {torch.bfloat16, torch.float32}` | Torch `AdamW` over FP32 parameters (see [Known Issues](#known-issues-and-scope)) |
| `AdamW`, EP64, torch dispatcher | Out of memory in the first backward: a 54 GiB allocation per MoE layer | HybridEP dispatcher in 16-node rack segments |
| (Earlier) MoE blocks kept unsharded after forward | Out of memory in the first training step | `moe_parallelizer.reshard_after_forward: true` |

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
- **Generation KL is about 0.03** with SGLang BF16, likely from MoE routing
  differences. NeMo RL's routing replay (R3) is not available with SGLang, and
  its vLLM routed-experts capture patch does not apply to the vLLM version in
  vllm-project/vllm#71117 yet.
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
