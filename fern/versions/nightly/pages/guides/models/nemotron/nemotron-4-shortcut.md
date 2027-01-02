---
title: "Nemotron 4 Shortcut"
---
This guide covers full-parameter GRPO (no LoRA) for Nemotron 4 Shortcut with NeMo AutoModel training, non-colocated BF16 vLLM generation, Router Replay (R3) and the SingleController runtime on GB200.

Nemotron 4 Shortcut (`Nemotron4ForConditionalGeneration`, `model_type: nemotron4`) is a mixture-of-experts language model with a vision tower and multi-token-prediction heads. Its decoder layers are independent blocks on a wide residual stream of three streams, and each layer is one of four types: `linear_attention` (a gated-delta-product mixer), `mlp`, `shortcut_moe_attn` and `shortcut_moe_gdp`. The MoE layers have 512 routed experts with top-10 routing, and the attention layers use a sparse-attention indexer (`index_topk` 2048). Two sizes exist:

| Model | Parameters | Layers | Hidden size |
| --- | --- | --- | --- |
| Lightning | 95B total, 7B active | 44 | 3,072 |
| Super | 422B total, 24B active | 56 | 5,632 |

> [!IMPORTANT]
> **Early access.** Validated with one 120-step text-only GRPO run of Lightning on 5 GB200 nodes and one 110-step run of Super on 18 GB200 nodes, both at 4,096 total tokens. The Super run stopped at step 110 when the scheduler preempted it. The integration lives on the [`nemotron4-support` branch](https://github.com/NVIDIA-NeMo/RL/tree/nemotron4-support) and depends on upstream commits that no released container has together; see [Build the Environment](#build-the-environment).

## Support Status

| Level | Lightning | Super |
| --- | --- | --- |
| Functionally Ready | Reached on the full 44-layer model: a 120-step GRPO run with 12 AIME evaluations and checkpoint saves, plus a separate checkpoint resume check ([results](#reference-results)) | Reached on the full 56-layer model: a 110-step GRPO run with 11 AIME evaluations and checkpoint saves, plus a separate checkpoint resume check. Generation KL drifts upward gently ([results](#super-reference-results)) |
| Long-Run Convergence Validated | Not reached (one seed) | Not reached (one seed, 110 steps) |

## What's Supported

| Capability | Lightning | Super |
| --- | --- | --- |
| Modality / algorithm | Text, GRPO; the vision tower is not built for training | Same |
| Training | AutoModel on 4 nodes (16 GPUs): FSDP2, EP16 with the HybridEP dispatcher inside one NVL72 rack segment, activation checkpointing, FlashAttention-4 attention, cuDNN gated-delta-product kernels | AutoModel on 16 nodes (64 GPUs): the same stack with EP64, 8 experts per GPU |
| Generation | vLLM on 1 node (4 GPUs): one TP4 / EP4 engine, CUDA graphs on, started from `load_format: dummy` so the first refit supplies every weight | vLLM on 2 nodes (8 GPUs): one TP8 / EP8 engine across both nodes, otherwise the same |
| Allocation | 5 nodes | 18 nodes, one whole NVL72 rack |
| Router Replay | On. The policy replays vLLM's top-10 experts in both the log-probability and training forwards | Same |
| Runtime | SingleController, synchronous: every step trains on rollouts from the current weights | Same |
| Precision | BF16 training and serving, with FP32 master weights kept as BF16 parameters plus int16 remainders | Same |
| Sequence limits | 3,072 response tokens, 4,096 total tokens, up to 1,024 prompt tokens | Same |

## Build the Environment

No released container has all of these versions, so build a custom image in three steps: a NeMo RL base image, a vLLM wheel built from source, and one layering script. The tested stack:

| Component | Tested version |
| --- | --- |
| NeMo RL | The [`nemotron4-support` branch](https://github.com/NVIDIA-NeMo/RL/tree/nemotron4-support) |
| Base image | NeMo RL `3b6b87495` ([#5810](https://github.com/NVIDIA-NeMo/RL/pull/5810)), built from `docker/Dockerfile` for arm64 (GB200). It supplies Python 3.13, torch 2.13 in the AutoModel environment, torch 2.14 and vLLM 0.35 in the vLLM environments, and DeepEP / HybridEP |
| AutoModel | `9c5ed96d` on `main`, the submodule commit of this branch. Shortcut Router Replay needs [NVIDIA-NeMo/Automodel#5494](https://github.com/NVIDIA-NeMo/Automodel/pull/5494) (`9a459a5`) or later; the recipes in [#5434](https://github.com/NVIDIA-NeMo/Automodel/pull/5434) are not needed |
| vLLM | A source build of `main` at [`cf7709fcc`](https://github.com/vllm-project/vllm/commit/cf7709fcc01a39eb5b86f65361e297f150f8557b), installed into both vLLM worker environments |
| FlashAttention-4 | `flash_attn/cute` built from [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/commit/b038b4974f26ba3bc8ab3c8b840c60b0432ce39b) at `b038b497`, the ref AutoModel's Dockerfile pins. The `flash-attn-4==4.0.0b33` release on PyPI does not work (see [Known Issues](#known-issues-and-scope)) |
| Transformers | `5.22.2` in the AutoModel and vLLM environments, the version AutoModel `9c5ed96d` pins |
| Hardware | GB200 NVL72 with 4 GPUs per node: 5 nodes for Lightning and 18 for Super. Use Slurm `--segment=5` and `--segment=18` so the expert-parallel group stays inside one rack |

The branch does not update `pyproject.toml` or `uv.lock`, so `uv sync` alone does not build this environment, and `uv lock` does not resolve: every AutoModel commit with Shortcut support pins `transformers==5.22.2`, while NeMo RL's own requirement is `transformers<=5.21.1`. The conflict clears when NeMo RL moves to an AutoModel release that includes the model.

### 1. Check out the branch

```bash
git clone -b nemotron4-support https://github.com/NVIDIA-NeMo/RL.git && cd RL
git submodule update --init --depth 1 3rdparty/Automodel-workspace/Automodel
```

The commands below run from this checkout. `WORK` is a directory on a filesystem that your build nodes share, and `BASE`, `WHEEL_DIR` and `IMAGE` are paths of image files and a wheel directory under it.

### 2. Build the base image

Build the NeMo RL release image at commit `3b6b87495` on an arm64 host, then convert it for Slurm with pyxis ([instructions](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/docker.md)):

```bash
docker buildx build -f docker/Dockerfile \
    --build-arg NRL_GIT_REF=3b6b87495 \
    --tag <registry>/nemo-rl:3b6b874 --push https://github.com/NVIDIA-NeMo/RL.git
enroot import -o $WORK/base.sqsh docker://<registry>/nemo-rl:3b6b874
```

The reference runs used the CI-built image of this commit. A local build has not been compared with it.

### 3. Build the vLLM wheel

The build runs inside the base image, in its vLLM worker environment, so the wheel matches the image's torch and CUDA. It needs about 48 cores and took 1 h 30 min:

```bash
srun -N1 -c 48 --mem=120G --container-image=$WORK/base.sqsh --container-remap-root \
    --container-mounts=$WORK:/work,$PWD:/work/RL --no-container-mount-home \
    env VLLM_REF=cf7709fcc01a39eb5b86f65361e297f150f8557b OUT_DIR=/work/wheels SRC_DIR=/work/vllm-src \
    bash /work/RL/tools/nemotron4/image/build_vllm_wheel.sh
```

### 4. Layer the stack

[`layer_image.sh`](https://github.com/NVIDIA-NeMo/RL/blob/nemotron4-support/tools/nemotron4/image/layer_image.sh) installs AutoModel and its dependencies, restores the NVSHMEM / NCCL / cuBLAS / cuDNN versions that the dependency install downgrades, builds FlashAttention-4 from source, installs the vLLM wheel into both vLLM environments, and prints a package manifest. It uses `--no-deps` for every install into an existing environment except AutoModel's own dependencies and the packages the wheel needs and the image lacks:

```bash
srun -N1 -c 16 --mem=60G --container-image=$WORK/base.sqsh --container-remap-root \
    --container-save=$WORK/nemotron4.sqsh \
    --container-mounts=$WORK:/work,$PWD:/work/RL --no-container-mount-home \
    bash -c 'VLLM_WHEEL=$(ls /work/wheels/vllm-*.whl) MANIFEST=/work/manifest.txt bash /work/RL/tools/nemotron4/image/layer_image.sh'
```

`--container-save` writes the new image. With Docker, run the same script in a container of the base image and commit it; that route has not been tested here.

### 5. Check the image

Compare `manifest.txt` with the [reference manifest](../../../assets/nemotron4-shortcut/image-manifest.txt), which lists every package of the three worker environments in the image used for the reference runs. The ones that matter most:

| Environment | Package | Version |
| --- | --- | --- |
| AutoModel | `nemo-automodel` | `0.9.0+9c5ed96` (editable, from the submodule path) |
| AutoModel | `transformers` | `5.22.2` |
| AutoModel | `flash-attn-4` | `4.0.0b34.dev0+gb038b49` |
| AutoModel | `nvidia-cutlass-dsl` / `quack-kernels` | `4.8.0` / `0.6.5` |
| AutoModel | `nvidia-nvshmem-cu13` / `nvidia-nccl-cu13` | `3.7.2` / `2.30.7` |
| vLLM (both) | `vllm` | `0.36.0rc1.dev1150+gcf7709fcc` |
| vLLM (both) | `transformers` | `5.22.2` |

This procedure was run end to end from the CI-built base image: the wheel build took 1 h 30 min, the layering 16 min, and the package list of the resulting image is identical to the reference manifest (1,093 entries across the three environments). A two-step proxy run with checkpointing on that image, launched with `launch_slurm.sh`, passed: exit 0, `gen_kl_error` 3.5×10⁻⁴, no backfilled routes, step 2 saved.

Then run the [vLLM-alone check](#reproduce-the-runs), which exercises the wheel, the FlashInfer kernels and the Shortcut model code before any RL.

At run time the environments are baked into the image, so the launcher uses `uv run --no-sync` and sets `NRL_IGNORE_VERSION_MISMATCH=1`: the layered packages intentionally differ from the versions NeMo RL pins. If you instead refresh the environments at run time, set `NRL_FORCE_REBUILD_VENVS=true` for the first run, and `UV_LOCK_TIMEOUT=3600` on multi-node runs because all nodes contend on one lock in the shared uv cache. The reference runs needed neither.

## Get the Weights and Data

Set `policy.model_name` to a local copy of the Lightning (187 GB) or Super (812 GB) Midtrained BF16 checkpoint, including `config.json`, the tokenizer files and `chat_template.jinja`; `policy.tokenizer.name` follows it. The reference runs did not set `trust_remote_code`. Only the training workers read the weights: vLLM starts from `load_format: dummy`, and the first refit supplies every weight.

| Dataset | Use |
| --- | --- |
| `DAPOMath17K` | Training |
| `DAPOMathAIME2024` | Validation: 256 of the 960 rows, one response per row |

## Example Recipes

| Recipe | Validated sequence length | Training parallelism | Rollout parallelism | `max_new_tokens` | Purpose |
| --- | --- | --- | --- | --- | --- |
| [`grpo-nemotron4-lightning-5n4g-automodel-ep16-vllm-r3-single-controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/nemotron4-support/examples/configs/recipes/llm/grpo-nemotron4-lightning-5n4g-automodel-ep16-vllm-r3-single-controller.yaml) | 4,096 | 4 nodes, EP16 | 1 node, TP4 / EP4 | 3,072 | Full Lightning training, 5 nodes |
| [`grpo-nemotron4-super-18n4g-automodel-ep64-vllm-r3-single-controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/nemotron4-support/examples/configs/recipes/llm/grpo-nemotron4-super-18n4g-automodel-ep64-vllm-r3-single-controller.yaml) | 4,096 | 16 nodes, EP64 | 2 nodes, TP8 / EP8 | 3,072 | Full Super training, 18 nodes |
| [`grpo-nemotron4-lightning-proxy-3n4g-automodel-ep8-single-controller-smoke.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/nemotron4-support/examples/configs/recipes/llm/grpo-nemotron4-lightning-proxy-3n4g-automodel-ep8-single-controller-smoke.yaml) | 2,048 | 2 nodes, EP8 | 1 node, TP4 / EP4 | 1,024 | Two-step plumbing check on a 12-layer cut of the model |

### Choose a recipe

Start with the proxy recipe to check a new image or code change. It exercises generation, refit, Router Replay, training and checkpointing. Its rewards are zero and meaningless, so look only at whether it runs and whether `train/gen_kl_error` stays near 0.0005. The proxy runs at 2,048 tokens, so it does not reach the sparse-attention path (see [Known Issues](#known-issues-and-scope)). Build its input from the full checkpoint:

```bash
srun -N1 -c 8 --mem=64G --container-image=$IMAGE --container-mounts=$WORK:/work,$PWD:/work/RL --no-container-mount-home \
    /opt/nemo_rl_venv/bin/python /work/RL/tools/nemotron4/make_layer_proxy.py <Lightning-checkpoint-dir> <Lightning-12layers-dir>
```

The tool keeps the first 12 decoder layers, which contain all four layer types, and every non-decoder tensor.

Use the 5-node recipe to train Lightning and the 18-node recipe to train Super. Super has no proxy run: its first gate is the [multi-node vLLM check](#reproduce-the-runs) on the real checkpoint, and its first training run doubles as the short run. The Super recipe differs from the Lightning one only in sizes. No smaller or colocated full-model layout has been tested.

### Reference recipe settings

| Setting | Value |
| --- | --- |
| Rollout batch | 32 prompts × 8 responses = 256 trajectories per step |
| Training batch | Global 256, microbatch 1 |
| Optimizer | Transformer Engine `FusedAdam`, LR `1e-6`, weight decay `0.1`, betas `(0.9, 0.95)`, BF16 moments, FP32 master weights |
| Schedule | 5 steps of linear warmup from 1% of the LR, then constant |
| Loss | `normalization: sequence_mean`; no reference-policy KL; clip 0.2 / 0.28; truncated importance sampling ratio 2 |
| Validation | Every 10 steps |
| Router Replay | `policy.router_replay.enabled: true` and `vllm_cfg.enable_prefix_caching: true`. Sequence packing must stay off (see the [Router Replay guide](/guides/router-replay)) |
| Generation memory | vLLM `gpu_memory_utilization: 0.8` |
| Checkpointing | Every 10 steps, latest kept, about 1.1 TB each for Lightning and 4.8 TB for Super |

### Launch

In a 5-node allocation, with a Ray cluster running (see [Cluster Setup](/environment-start/cluster)):

```bash
uv run --no-sync examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-nemotron4-lightning-5n4g-automodel-ep16-vllm-r3-single-controller.yaml \
  policy.model_name=<Lightning-checkpoint-dir> \
  checkpointing.checkpoint_dir=<shared-checkpoint-dir>
```

`cluster.num_nodes` in the recipe (5) must match the Slurm allocation: four nodes train and one generates. Request the nodes with `--segment=5` so the EP16 group stays inside one NVL72 rack. For Super, use the 18-node recipe and `--segment=18`: sixteen nodes train at EP64 and two generate at TP8 / EP8, and the allocation is one whole rack. To continue a run, launch again with the same `checkpoint_dir`: it resumes from the latest checkpoint. Check your storage quota first, because each checkpoint is about 1.1 TB.

### Reproduce the runs

Every run below uses the image from [Build the Environment](#build-the-environment) and [`launch_slurm.sh`](https://github.com/NVIDIA-NeMo/RL/blob/nemotron4-support/tools/nemotron4/launch_slurm.sh), which submits the repository's `ray.sub` with the branch's `nemo_rl` and `examples` mounted over the image's copies. Set these once:

```bash
export IMAGE=$WORK/nemotron4.sqsh ACCOUNT=<slurm-account> PARTITION=<partition> \
       HF_HOME=$WORK/hf_home RUN_ROOT=$WORK/runs
# QOS=<qos> and TIME=<hh:mm:ss> are optional; the default time limit is 4 hours.
```

`HF_HOME` is the dataset cache and must be readable from every node. Each launch prints its log directory; the `Total step time`, `step_metrics` and `Validation step` lines of `ray-driver.log` carry the numbers quoted below. The times are from the reference runs and include about 4 minutes of worker setup.

| # | Run | Command | What you should see |
| --- | --- | --- | --- |
| 1 | Lightning: vLLM alone on the real checkpoint, 1 node | `srun -N1 --gres=gpu:4 --exclusive --container-image=$IMAGE --container-mounts=$WORK:/work,$PWD:/work/RL,<checkpoint-parent>:<checkpoint-parent> --no-container-mount-home env VLLM_USE_RUST_FRONTEND=0 /opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker/bin/python /work/RL/tools/nemotron4/vllm_check.py <Lightning-checkpoint-dir> --tp 4 --expert-parallel` | `VLLM_CHECK_OK` and coherent answers to the four prompts (for example 391 for 17×23). Load took about 250 s: weights 18 s, FlashInfer autotune 64 s, CUDA graph capture 25 s |
| 2 | Build the 12-layer proxy | The command under [Choose a recipe](#choose-a-recipe) | 8 minutes; 504 tensors in 9 shards, 50 GB; layer types `linear_attention`, `mlp`, `shortcut_moe_attn` and `shortcut_moe_gdp` all present |
| 3 | Proxy GRPO smoke, 3 nodes, 2 steps | `MODEL=<proxy-dir> tools/nemotron4/launch_slurm.sh proxy 2 proxy-smoke` | Exit 0 in about 9 minutes. `gen_kl_error` 3.4×10⁻⁴ to 3.5×10⁻⁴, `routed_experts_backfilled_rate` 0, reward and gradient norm 0 (the 12-layer model emits noise) |
| 4 | Proxy checkpoint save, then resume | `MODEL=<proxy-dir> tools/nemotron4/launch_slurm.sh proxy 2 proxy-ckpt checkpointing.enabled=true`, then the same command with `3` steps | The first run writes `step_2`. The second restores it and runs only step 3 |
| 5 | Full-model short run, 5 nodes, 5 steps with one validation and one checkpoint | `MODEL=<Lightning-checkpoint-dir> tools/nemotron4/launch_slurm.sh full 5 short grpo.val_period=5 checkpointing.save_period=5` | About 25 minutes. Reward 0.25–0.36, `gen_kl_error` about 2.0×10⁻⁴, gradient norm 0.13–0.49, AIME accuracy 17.6% at step 5, a 1.1 TB checkpoint |
| 6 | Full-model resume | The same command with `6` steps | About 12 minutes: restores `step_5`, runs step 6 |
| 7 | The 120-step reference run | `MODEL=<Lightning-checkpoint-dir> TIME=16:00:00 PARTITION=<long-partition> tools/nemotron4/launch_slurm.sh full 120 long` | 5 h 40 min; the numbers in [Reference results](#reference-results). If the job hits its time limit, launch the same command again: it resumes from the latest checkpoint |
| 8 | Super: vLLM alone on the real checkpoint, 2 nodes | `sbatch -N2 --ntasks-per-node=1 --gres=gpu:4 --exclusive -A <account> -p <partition> --wrap "IMAGE=$IMAGE MODEL=<Super-checkpoint-dir> tools/nemotron4/vllm_check_multinode.sh"` | `RAY_GPUS 8 of 8`, `VLLM_CHECK_OK` and coherent answers (391 for 17×23, the primes 53, 59 and 61, x = 7). The 812 GB checkpoint loaded in about 370 s. The job can end with a non-zero status because the worker node's Ray process dies when the head node stops Ray; the script handles this |
| 9 | Super: first GRPO run, 18 nodes, 2 steps, ends with a checkpoint save | `MODEL=<Super-checkpoint-dir> tools/nemotron4/launch_slurm.sh super 2 super-smoke` | 18 minutes. Reward 0.66 then 0.78, `gen_kl_error` 3.0×10⁻⁴ and 2.8×10⁻⁴, no backfilled routes, steps of 233–260 s, and a complete 4.8 TB checkpoint saved without an out-of-memory error. The first weight sync fails without the partial-weight-update fix in `vllm_backend.py` (see [Known Issues](#known-issues-and-scope)) |
| 10 | Super: resume | The same command with `3` steps | 15 minutes: restores the 4.8 TB `step_2`, runs step 3 (reward 0.77) and saves `step_3` |
| 11 | Super: the reference run | `MODEL=<Super-checkpoint-dir> TIME=16:00:00 PARTITION=<long-partition> tools/nemotron4/launch_slurm.sh super 120 super-long` | The recipe sets 120 steps. The reference run stopped at step 110 after 7 h 54 min, when the scheduler preempted it, and was not resumed; the numbers are in [Super reference results](#super-reference-results). Launching the same command again resumes from the latest checkpoint |

The proxy rewards are zero by construction, so runs 3 and 4 check plumbing and numerics only: generation, weight sync, Router Replay, the log-probability and training passes, and checkpointing. Run 3 also does not reach the sparse-attention path (see [Known Issues](#known-issues-and-scope)); runs 5, 7, 9 and 11 do. Runs 1 to 7 are Lightning and runs 8 to 11 are Super.

## Reference Results

This section covers Lightning; [Super](#super-reference-results) follows the Lightning step timing.

The reference run is one 120-step experiment with the 5-node recipe on GB200, started from the Midtrained checkpoint and run as a single 5 h 40 min job. There is no step-0 evaluation: the first AIME point is after step 10.

![Nine panels for the Nemotron 4 Shortcut Lightning GRPO run: AIME 2024 accuracy and mean response length, gradient norm; training reward, truncation rate and mean response length; generation KL, policy KL and approximate entropy.](../../../assets/nemotron4-shortcut/nemotron4-shortcut-nine-panels.png)

| AIME 2024, by GRPO step | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 18.0% | 22.3% | 23.8% | 28.9% | 35.9% | 37.9% | 46.5% | 48.4% | 52.7% | 52.3% | 54.7% | 60.5% |
| Mean response length (tokens) | 2,614 | 2,642 | 2,659 | 2,632 | 2,560 | 2,439 | 2,294 | 2,207 | 2,087 | 2,124 | 2,117 | 1,869 |

| Training measurement | Steps 1–20 | Steps 61–80 | Steps 101–120 |
| --- | --- | --- | --- |
| Reward | 0.31 | 0.64 | 0.73 |
| Mean response length (tokens) | 2,168 | 1,878 | 1,587 |
| Generation KL (mean) | 0.00020 | 0.00019 | 0.00020 |

| Training measurement | Steps 1–10 | Steps 111–120 |
| --- | --- | --- |
| Truncated at 3,072 tokens | 44% | 15% |
| Approximate entropy | 0.52 | 0.40 |

**The gain comes with shorter responses.** Training truncation fell from 44% to 15% while the mean response length fell from about 2,170 to about 1,590 tokens. A truncated response never reaches its answer, so finishing within the limit is part of the improvement. The run does not separate that from better answers, because validation truncation is not logged.

- **Generation KL** is the difference between vLLM's and the trainer's log-probabilities on the same tokens, not a reference-policy loss. It stays between 0.00017 and 0.00022 for the whole run, so training and serving agree closely with Router Replay on. **Policy KL** is the same comparison in the other direction, and its largest value is 0.00022.
- **Training loss** is not plotted. With advantages centered in each prompt group, it stays within ±5×10⁻⁴ (median magnitude 1.6×10⁻⁵) and says nothing about progress.
- **Gradient norm** is normally 0.1–0.2. Two steps exceeded 1: 1.48 at step 2 and 9.87 at step 11. Clipping at `max_grad_norm: 1.0` limits them, and neither changed the generation KL.
- **AIME points are noisy.** Each is one response for each of 256 rows, so differences of a few points are not meaningful.
- **One seed.** This run shows the recipe trains and improves; it does not establish how much of the gain is typical.

### Step Timing

![Two panels: step time split into weight sync, waiting for generation, policy training, log-probabilities and other work; and AIME validation time at each evaluation.](../../../assets/nemotron4-shortcut/nemotron4-shortcut-step-time.png)

| Phase | Median |
| --- | --- |
| Step without validation | 152 s |
| — weight sync to vLLM | 12 s |
| — waiting for generation | 52 s |
| — policy training | 46 s |
| — log-probabilities | 7 s |
| Step with AIME validation and a checkpoint (every 10th) | 314 s |
| AIME validation alone | 140 s (155 s at step 10, 114 s at step 120) |
| Checkpoint save | 18 s |

The step right after each validation takes about 102 s because its rollouts were already generated during validation. Validation gets faster as responses get shorter. The job needed 234 s for worker setup before step 1. The whole job took 5 h 40 min for 120 steps, about 2.8 minutes per step on average.

All values are raw and unsmoothed. Download the figures as SVG ([results](../../../assets/nemotron4-shortcut/nemotron4-shortcut-nine-panels.svg), [timing](../../../assets/nemotron4-shortcut/nemotron4-shortcut-step-time.svg)) or the [metrics as JSON](../../../assets/nemotron4-shortcut/nemotron4-shortcut.json). To redraw them:

```bash
uv run fern/versions/nightly/pages/assets/nemotron4-shortcut/plot_nemotron4_shortcut.py
```

## Super Reference Results

The Super reference run is one experiment on 18 GB200 nodes (16 training, 2 generation) with the recipe's settings. It ran for 7 h 54 min, reached step 110 of the recipe's 120 and was then preempted by the scheduler, right after it saved the step-110 checkpoint. It was not resumed. There is no step-0 evaluation: the first AIME point is after step 10.

![Nine panels for the Nemotron 4 Shortcut Super GRPO run: AIME 2024 accuracy and mean response length, gradient norm; training reward, truncation rate and mean response length; generation KL, policy KL and approximate entropy.](../../../assets/nemotron4-shortcut/nemotron4-shortcut-super-nine-panels.png)

| AIME 2024, by GRPO step | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 53.1% | 54.3% | 60.5% | 72.7% | 77.3% | 78.5% | 80.5% | 82.8% | 80.1% | 82.4% | 84.4% |
| Mean response length (tokens) | 2,225 | 2,244 | 2,131 | 1,954 | 1,776 | 1,652 | 1,591 | 1,627 | 1,793 | 1,761 | 1,453 |

| Training measurement | Steps 1–20 | Steps 61–80 | Steps 101–110 |
| --- | --- | --- | --- |
| Reward | 0.70 | 0.84 | 0.84 |
| Truncated at 3,072 tokens | 25% | 11% | 11% |
| Mean response length (tokens) | 1,660 | 1,207 | 1,302 |
| Approximate entropy | 0.67 | 0.59 | 0.49 |
| Generation KL (mean) | 0.00029 | 0.00030 | 0.00037 |

- **Generation KL drifts upward.** It stays between 0.00024 and 0.00040 for the whole run, about three times below 0.001, which the bring-up guidance treats as the level where a mismatch needs investigating. But unlike Lightning's flat curve it rises: the mean is 0.00029 over steps 1–50 and 0.00033 over steps 61–110, the fitted slope over the last 50 steps is +1.8×10⁻⁶ per step, and the largest value, 0.00040, is at step 110. Entropy falls over the same steps (0.67 to 0.49). The cause has not been investigated, and the run ends before showing whether the drift continues.
- **Policy KL** is the same comparison in the other direction. Its largest value is 0.00040.
- **Router Replay** captured routed experts with no backfill in all 110 steps.
- **Training loss** is not plotted. It stays within ±6×10⁻⁵ (median magnitude 1.0×10⁻⁵) and says nothing about progress.
- **Gradient norm** has a median of 0.19 and a maximum of 0.32, so clipping at `max_grad_norm: 1.0` never applied.
- **AIME points are noisy.** Each is one response for each of 256 rows, so differences of a few points are not meaningful.
- **One seed, 110 steps.** This run shows the recipe trains and improves; it does not establish how much of the gain is typical, and the recipe's 120 steps were not reached.

### Super Step Timing

![Two panels: step time split into weight sync, waiting for generation, policy training, log-probabilities and other work; and AIME validation time at each evaluation.](../../../assets/nemotron4-shortcut/nemotron4-shortcut-super-step-time.png)

| Phase | Median |
| --- | --- |
| Step without validation | 230 s |
| — weight sync to vLLM | 16 s |
| — waiting for generation | 69 s |
| — policy training | 90 s |
| — log-probabilities | 14 s |
| Step with AIME validation and a checkpoint (every 10th) | 458 s |
| AIME validation alone | 194 s (235 s at step 10, 162 s at step 110) |
| Checkpoint save | 26 s |

The step after each validation takes about 162 s because its rollouts were already generated during validation. The job needed 284 s for worker setup before step 1. Figures, as SVG: [results](../../../assets/nemotron4-shortcut/nemotron4-shortcut-super-nine-panels.svg) and [timing](../../../assets/nemotron4-shortcut/nemotron4-shortcut-super-step-time.svg). The metrics for both models are in the [JSON](../../../assets/nemotron4-shortcut/nemotron4-shortcut.json), and the plot script draws all four figures.

## Known Issues and Scope

- **FlashAttention-4 must come from the AutoModel-pinned source.** AutoModel's sparse attention indexer passes block-sparse tensors with 128-key blocks. The `flash-attn-4==4.0.0b33` wheel that `pyproject.toml` pins rejects them with `Block sparse tensors forward have block size 128, which must be a multiple of 256`. The path only runs when the sequence is longer than `index_topk` (2,048), so a short run does not reveal it.
- **Two vLLM patches skip on vLLM main.** The NeMo RL patches for the Nano Omni final vision LayerNorm and projector loader are written against the vLLM 0.35 source. On vLLM main they skip with a message, and Nemotron 4 Shortcut does not use that code. Other models that need the patched LayerNorm behavior should not use this image.
- **AutoModel `forward` has a fixed signature.** NeMo RL drops its `use_cache=False` argument for forwards that do not name it.
- **The cuDNN gated-delta-product C++ launcher falls back to Python** (`'Tensor' object has no attribute 'data_ptr'`). Training runs correctly; the effect on speed has not been measured.
- **Config loading logs an `[ERROR]` line** about `moe_router_bias_space` missing from the docstring. It has no effect.
- **Checkpoints are about 1.1 TB** for Lightning and 4.8 TB for Super, because they include FP32 master weights and optimizer state. With `keep_top_k: 1`, a save briefly holds two.
- **Weight sync needs a partial-weight-update declaration on vLLM main.** vLLM main's Shortcut check raises unless a `load_weights` call holds an indexer weight or vLLM sees a weight update running. NeMo RL sends weights in 2 GB batches. Super's first batch held no indexer weight, which fits its embedding (about 3 GB) being larger than a batch, and its first weight sync failed. This branch sets vLLM's flag around each plain-path load (`_partial_weight_update` in `vllm_backend.py`), and does nothing on a vLLM without the flag. Lightning passed without it only because an indexer weight landed in its first batch.
- **Super needs a whole NVL72 rack.** Eighteen nodes with `--segment=18` can wait a long time on a busy cluster. A preemptible queue can also stop a long run: the reference run was preempted at step 110 after saving that checkpoint.
- **Super's generation KL rises gently** over the 110 steps (see [Super reference results](#super-reference-results)).
- **Only one layout per model has been tested:** EP16 on one 5-node segment for Lightning and EP64 inside one 18-node rack for Super. No second layout has been run.
- **Not tested**: LoRA, colocated generation, asynchronous rollouts, FP8 serving, image inputs, MTP training, context parallelism, longer sequences, other hardware, and additional seeds.
