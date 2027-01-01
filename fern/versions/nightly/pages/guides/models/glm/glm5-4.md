---
title: "GLM-5.4"
---
This guide covers full-parameter GRPO (no LoRA) for GLM-5.4 with NeMo AutoModel training, non-colocated BF16 vLLM generation, Router Replay (R3) and the SingleController runtime on GB200.

GLM-5.4 (`zai-org/GLM-5.4-BF16`, `model_type: glm_loop`) is a 743-billion-parameter MoE with 256 routed experts (top-8), DeepSeek Sparse Attention, and about 1.5 TB of BF16 weights. It is a looped model: of its 78 layers, 26 run once, the next 28 run twice with shared weights, and the last 24 run once, so each token passes through 106 layer visits.

> [!IMPORTANT]
> **Early access.** Validated with one 100-step text-only GRPO run at 4,096 total tokens on 48 GB200 nodes. The integration lives on the [`glm5.4-support` branch](https://github.com/NVIDIA-NeMo/RL/tree/glm5.4-support) and depends on open upstream PRs; see [Build the Environment](#build-the-environment).

## Support Status

| Level | Status | Evidence |
| --- | --- | --- |
| Functionally Ready | **Reached** | 100 GRPO steps and 10 AIME evaluations, plus a step-0 baseline, on the full 78-layer model, including checkpoint save and optimizer resume across 2 h jobs ([results](#reference-results)) |
| Long-Run Convergence Validated | Not reached | One seed; no full-length or repeated run |

## What's Supported

| Capability | Configuration |
| --- | --- |
| Modality / algorithm | Text, GRPO; the vision tower is frozen |
| Training | AutoModel on 32 nodes (128 GPUs): FSDP2, EP64 with the HybridEP dispatcher inside 16-node rack segments, experts FSDP-sharded 2 ways across segments, activation checkpointing, SDPA attention |
| Generation | vLLM on 16 nodes (64 GPUs): four TP16 / EP16 engines, 4 nodes each |
| Router Replay | On. The policy replays vLLM's top-8 experts for each of the 106 layer visits, in both the log-probability and training forwards |
| Runtime | SingleController, synchronous: every step trains on rollouts from the current weights |
| Precision | BF16 training and serving, with FP32 master weights kept as BF16 parameters plus int16 remainders |
| Sequence limits | 3,072 response tokens, 4,096 total tokens, up to 1,024 prompt tokens |

## Build the Environment

No released container has all of these versions, so build a custom image.

| Component | Tested version |
| --- | --- |
| NeMo RL | The [`glm5.4-support` branch](https://github.com/NVIDIA-NeMo/RL/tree/glm5.4-support) |
| AutoModel | `e7dd02a4`, the merge of [NVIDIA-NeMo/Automodel#5465](https://github.com/NVIDIA-NeMo/Automodel/pull/5465) and this branch's submodule commit, plus two open draft fixes: [#5494](https://github.com/NVIDIA-NeMo/Automodel/pull/5494) for Router Replay and [#5510](https://github.com/NVIDIA-NeMo/Automodel/pull/5510) for optimizer resume |
| vLLM | A source build of the open [vllm-project/vllm#77220](https://github.com/vllm-project/vllm/pull/77220) at `f7cfc345`. The PR has moved since; newer commits are untested here |
| Transformers | `5.22.2` in the vLLM environments |
| Hardware | GB200 NVL72, 48 nodes with 4 GPUs each. Use Slurm `--segment=16` so each EP64 group stays inside one rack |

Check out the branch and add the two AutoModel fixes to the submodule:

```bash
git clone -b glm5.4-support https://github.com/NVIDIA-NeMo/RL.git && cd RL
git submodule update --init --depth 1000 3rdparty/Automodel-workspace/Automodel
cd 3rdparty/Automodel-workspace/Automodel
git fetch origin pull/5494/head pull/5510/head
git cherry-pick 4f39cab50e9c41f6c0edf52e67702353676735b4 857a50fb51e570010c486dfe6b15ae15db7b09fc
```

The branch does not update `pyproject.toml` or `uv.lock`, so `uv sync` alone does not build this environment. Install the vLLM wheel without dependency resolution (`--no-deps`) and check the CUDA libraries afterwards: resolving its dependencies replaced the container's NVSHMEM, NCCL, cuBLAS and cuDNN.

## Get Weights and Data

Set `policy.model_name` to a local copy of `zai-org/GLM-5.4-BF16`. Only the training workers read it: vLLM starts from `load_format: dummy`, and the first refit supplies every weight.

| Dataset | Use |
| --- | --- |
| `DAPOMath17K` | Training |
| `DAPOMathAIME2024` | Validation: 256 of the 960 rows, one response per row |

## Example Recipes

| Recipe | Purpose |
| --- | --- |
| [`grpo-glm5.4-48n4g-gb200-automodel-vllm-r3-single-controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/glm5.4-support/examples/configs/recipes/llm/grpo-glm5.4-48n4g-gb200-automodel-vllm-r3-single-controller.yaml) | The 48-node reference experiment below |
| [`grpo-glm5.4-proxy-5n4g-automodel-ep16-single-controller-smoke.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/glm5.4-support/examples/configs/recipes/llm/grpo-glm5.4-proxy-5n4g-automodel-ep16-single-controller-smoke.yaml) | Two-step plumbing check on 5 nodes, using a 12-layer cut of the model (4 layers from each region, about 190 GB) |

### Choose a recipe

Start with the 5-node recipe to check a new image or code change. It exercises generation, refit, Router Replay, training and checkpointing; its rewards mean nothing, so look only at whether it runs and whether `train/gen_kl_error` stays near 0.0005. Build its checkpoint with [`tools/glm5_4/make_layer_proxy.py`](https://github.com/NVIDIA-NeMo/RL/blob/glm5.4-support/tools/glm5_4/make_layer_proxy.py):

```bash
uv run --no-sync tools/glm5_4/make_layer_proxy.py <GLM-5.4-BF16-dir> <GLM-5.4-12layers-dir>
```

Use the 48-node recipe for training. No smaller or colocated full-model layout has been tested.

### Reference recipe settings

| Setting | Value |
| --- | --- |
| Rollout batch | 32 prompts × 8 responses = 256 trajectories per step |
| Training batch | Global 256, microbatch 1 |
| Optimizer | Transformer Engine `FusedAdam`, LR `1e-6`, weight decay `0.1`, betas `(0.9, 0.95)`, BF16 moments, FP32 master weights |
| Schedule | 5 steps of linear warmup from 1% of the LR, then constant |
| Loss | `normalization: sequence_mean`; no reference-policy KL; clip 0.2 / 0.28; truncated importance sampling ratio 2 |
| Log-probabilities | Computed in 1,024-token chunks (`policy.logprob_chunk_size`) |
| Validation | Every 10 steps |
| Router Replay | `policy.router_replay.enabled: true` and `vllm_cfg.enable_prefix_caching: true`. Sequence packing must stay off (see the [Router Replay guide](/guides/router-replay)) |
| Training memory | `moe_parallelizer.reshard_after_forward: true` and `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,garbage_collection_threshold:0.8,per_process_memory_fraction:0.88` on the policy workers |
| Generation memory | vLLM `gpu_memory_utilization: 0.8` |
| Checkpointing | Every 10 steps, all kept, 8.9 TB each |

### Launch

In a 48-node allocation, with a Ray cluster running (see [Cluster Setup](/environment-start/cluster)):

```bash
uv run --no-sync examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-glm5.4-48n4g-gb200-automodel-vllm-r3-single-controller.yaml \
  policy.model_name=<GLM-5.4-BF16-dir> \
  checkpointing.checkpoint_dir=<shared-checkpoint-dir> \
  checkpointing.checkpoint_must_save_by=00:01:40:00
```

`checkpoint_must_save_by` makes the job save and exit before a 2 h limit. To continue, launch again with the same `checkpoint_dir`: the run resumes from the latest checkpoint. Check your storage quota first, because the recipe keeps every checkpoint; set `checkpointing.keep_top_k` to limit them.

## Reference Results

The reference run is one experiment on 48 GB200 nodes, split into a chain of 2 h jobs that each resume from a checkpoint. Step 0 is a separate evaluation of the starting checkpoint with the same settings (`grpo.val_at_start=true`).

![Nine panels for the GLM-5.4 GRPO run: AIME 2024 accuracy, truncation rate and mean response length; training reward, truncation rate and mean response length; generation KL, policy KL and approximate entropy.](../../../assets/glm5-4/glm5.4-nine-panels.png)

| AIME 2024, by GRPO step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 43.8% | 48.8% | 64.1% | 72.3% | 76.2% | 72.7% | 72.7% | 74.2% | 72.3% | 75.0% | 75.0% |
| Truncated at 3,072 tokens | 54.3% | 50.0% | 35.5% | 23.8% | 19.1% | 16.8% | 16.4% | 14.1% | 14.5% | 13.3% | 14.8% |
| Accuracy of finished responses | 95.7% | 97.7% | 99.4% | 94.9% | 94.2% | 87.3% | 86.9% | 86.4% | 84.5% | 86.5% | 88.1% |
| Mean response length (tokens) | 2,431 | 2,326 | 2,091 | 1,853 | 1,722 | 1,642 | 1,532 | 1,538 | 1,594 | 1,581 | 1,641 |

| Training measurement | Steps 1–10 | Last 10 steps |
| --- | --- | --- |
| Reward | 0.65 | 0.84 |
| Truncation | 32% | 10% |
| Mean response length (tokens) | 1,872 | 1,208 |
| Generation KL | 0.00062 | 0.00059 |

**The AIME gain comes from finishing within the token limit.** A truncated response never reaches its answer, and every truncated one scored 0. Before training, 54% of responses were truncated, but 96% of the finished ones were already correct. As training shortens the responses, more of them finish and accuracy rises, mostly by step 40. Accuracy among finished responses falls from step 20 to step 80. One likely reason is that harder problems, which used to be cut off, now finish and are sometimes wrong. These results show that the training loop works; they do not show that the model reasons better. A run with a larger token limit would be needed to test that.

How to read the other panels:

- **Generation KL** is the difference between vLLM's and the trainer's log-probabilities on the same tokens, not a reference-policy loss. It stays at 0.0004–0.0008 for the whole run, so training and serving agree closely.
- **Policy KL** is the same comparison in the other direction. It is not clamped, so one unusual token can cause a spike. The largest value is 0.017.
- **Training loss** is not plotted. With advantages centered in each prompt group, it stays near zero (within ±10⁻⁴) and says nothing about progress.
- **Gradient norm** is not plotted. It has a median of 0.15 and one spike, 1.84 at step 96, which clipping at `max_grad_norm: 1.0` limits. It was back to 0.17 at the next step.
- **AIME points are noisy.** Each is one response for each of 256 rows, so differences of a few points are not meaningful.

### Step Timing

![Two panels: step time split into weight sync, waiting for generation, policy training, log-probabilities and other work; and AIME validation time at each evaluation.](../../../assets/glm5-4/glm5.4-step-time.png)

| Phase | Median |
| --- | --- |
| Step without validation | 278 s |
| — weight sync to vLLM | 154 s |
| — waiting for generation | 73 s |
| — policy training | 33 s |
| — log-probabilities | 7 s |
| Step with AIME validation and a checkpoint (every 10th) | 587 s |
| AIME validation alone | 259 s |
| Checkpoint save | 53 s |

Weight sync takes more than half of a normal step, so it is the first thing to optimize. The step after each validation is about 70 s shorter because its rollouts are already done. Each job also spends 5–7 minutes on setup after its containers start, and completes 15–17 steps in 2 h.

All values are raw and unsmoothed. Where a resumed job repeated steps, the later job's values are used. Download the figures as SVG ([results](../../../assets/glm5-4/glm5.4-nine-panels.svg), [timing](../../../assets/glm5-4/glm5.4-step-time.svg)) or the [metric data](https://github.com/NVIDIA-NeMo/RL/blob/glm5.4-support/fern/versions/nightly/pages/assets/glm5-4/glm5.4.json). Rebuild both figures with:

```bash
uv run fern/versions/nightly/pages/assets/glm5-4/plot_glm5.4.py
```

## Router Replay with a Looped Model

The 28 looped layers run twice with the same weights but can route a token to different experts each time, so routes must be recorded and replayed per visit, not per layer.

- **vLLM.** At the tested commit, vLLM returns zeros for the whole second pass (visits 54–81) and stores its routes over the first pass. NeMo RL fixes this with a runtime patch in [`patches.py`](https://github.com/NVIDIA-NeMo/RL/blob/glm5.4-support/nemo_rl/models/generation/vllm/patches.py).
- **AutoModel.** Each looped gate must replay a different route on each pass, which needs [NVIDIA-NeMo/Automodel#5494](https://github.com/NVIDIA-NeMo/Automodel/pull/5494).

## Known Issues and Scope

- **Checkpoints are 8.9 TB**: 1.5 TB of weights and 7.4 TB of optimizer state. `FusedAdam` keeps its moments in BF16 but writes them as FP32, which adds about 3 TB. For a checkpoint you will only evaluate, you can delete `policy/optimizer`; training can then no longer resume its optimizer state from it.
- **Optimizer resume fails without the `k_norm` fix.** The sparse-attention indexer's `k_norm` must stay FP32, but AutoModel cast its local shard to BF16. [NVIDIA-NeMo/Automodel#5510](https://github.com/NVIDIA-NeMo/Automodel/pull/5510) fixes this.
- **Attention is limited to SDPA.** The faster cuDNN and TileLang sparse-attention kernels need packed sequences, which Router Replay does not support yet.
- **`expandable_segments` is off.** With it on, the 12-layer proxy crashed with `cudaErrorIllegalAddress` when experts were FSDP-sharded at EP8. This branch now synchronizes before releasing cached memory, which passed a two-step proxy check. The reference run predates that change and kept `expandable_segments` off; the full model has not been run with it on.
- **vLLM logs allocation warnings during refit.** `memory allocation failed with OOM` appears about twice per step on some generation workers. The run continued normally each time, but it suggests little spare memory at `gpu_memory_utilization: 0.8`.
- **Not tested**: LoRA, colocated generation, asynchronous rollouts, FP8 serving, image inputs, MTP, context parallelism, longer sequences, other hardware, and additional seeds.
