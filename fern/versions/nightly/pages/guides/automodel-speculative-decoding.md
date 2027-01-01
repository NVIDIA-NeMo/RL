---
title: "Speculative Decoding Draft Co-Training on Automodel Backend"
---
This guide covers draft-model co-training on the Automodel backend: training a speculative-decoding drafter alongside the policy so it tracks the policy's drift during RL, then refitting both into vLLM for faster rollout generation.

This is the Automodel counterpart to the [Eagle3 Speculative Decoding](/guides/eagle3-speculative-decoding) guide, which covers the Megatron backend. Concepts (teacher signal, refit, why co-train at all) are shared between the two guides; this one is specific to the Automodel drafters and their config surface. For GRPO fundamentals, see the [GRPO guide](/guides/grpo).

## Supported Drafters

| `policy.draft.speculator_type` | Drafter family | Checkpoint examples | Requires |
| --- | --- | --- | --- |
| `"dspark"` | DSpark block drafter (multi-token block proposal) | `deepseek-ai/dspark_qwen3_8b_block7` | `policy.automodel_cfg.enabled=true` |
| `"dflash"` | DFlash block drafter (markov-free, confidence-free variant of DSpark) | `RedHatAI/*-speculator.dflash` | same as `dspark` |
| `"eagle3"` | EAGLE3 TTT (test-time-training) drafter | `RedHatAI/*-speculator.eagle3`, SGLang SpecForge native-flat checkpoints (e.g. `lmsys/SGLang-EAGLE3-*`) | Automodel (this guide) **or** Megatron (see the [Eagle3 guide](/guides/eagle3-speculative-decoding)) |

All three algorithms train alongside the policy on the same rollout batch, using the policy's own in-flight logits/hidden states as the distillation teacher (not a separate frozen verifier), and stream `draft.*` weights into vLLM on every refit so the next rollout speculates with the freshest drafter.

## Get Started

### Usage

Draft co-training requires the Automodel backend:

```yaml
policy:
  automodel_cfg:
    enabled: true
```

#### DSpark

```yaml
policy:
  draft:
    enabled: true
    model_name: deepseek-ai/dspark_qwen3_8b_block7
    speculator_type: "dspark"
    loss_weight: 1.0
    num_anchors: 32
    learning_rate: 1.0e-04
    ce_loss_alpha: 0.1
    l1_loss_alpha: 0.9
    confidence_loss_alpha: 1.0
    loss_decay_gamma: 4.0
    train_embed_and_head: true
  generation:
    vllm_kwargs:
      speculative_config:
        method: "dspark"
        model: ${policy.draft.model_name}
        num_speculative_tokens: 7
        attention_backend: "FLASH_ATTN"
        draft_sample_method: "probabilistic"
```

#### DFlash

Same fields as DSpark, but DFlash checkpoints have no confidence head, so `confidence_loss_alpha` defaults to `0.0` for `speculator_type: "dflash"`:

```yaml
policy:
  draft:
    enabled: true
    model_name: RedHatAI/Qwen3-8B-speculator.dflash
    speculator_type: "dflash"
    loss_weight: 1.0
    num_anchors: 32
    learning_rate: 1.0e-04
    ce_loss_alpha: 0.1
    l1_loss_alpha: 0.9
    loss_decay_gamma: 4.0
    train_embed_and_head: true
  generation:
    vllm_kwargs:
      speculative_config:
        method: "dflash"
        model: ${policy.draft.model_name}
        num_speculative_tokens: 7
        attention_backend: "FLASH_ATTN"
        draft_sample_method: "probabilistic"
```

#### EAGLE3

```yaml
policy:
  draft:
    enabled: true
    model_name: RedHatAI/Qwen3-8B-speculator.eagle3
    loss_weight: 1.0
    speculator_type: "eagle3"
    learning_rate: 1.0e-04
    ttt_steps: 3
    ttt_step_loss_decay: 1.0
    train_embed_and_head: true
  generation:
    vllm_kwargs:
      speculative_config:
        method: "eagle3"
        model: ${policy.draft.model_name}
        num_speculative_tokens: 3
```

`speculator_type` defaults to `"eagle3"` when omitted, so it can be left out (as in the snippet above) unless you want it explicit for readability.

### Config Reference

`policy.draft` is a discriminated union keyed on `speculator_type`, with each family's fields declared directly on `policy.draft` (no nested sub-blocks).

Shared across all three:

| Field | Description |
| --- | --- |
| `enabled` | Attach and train a draft model alongside the policy. |
| `model_name` | Pretrained draft checkpoint to start from. Required -- from-scratch draft init is not supported. |
| `speculator_type` | `"eagle3"` (default), `"dspark"`, or `"dflash"`. |
| `loss_weight` | Weight on the auxiliary draft loss term. |

`speculator_type: "dspark"` / `"dflash"`:

| Field | Default | Description |
| --- | --- | --- |
| `num_anchors` | `64` | Anchor blocks sampled per sequence each training forward. Draft-side transient memory scales with `num_anchors * block_size * vocab`; co-training shares the GPU with the full policy, so raise this only after confirming headroom (the shipped Qwen3-8B dspark/dflash recipes use `32`). |
| `learning_rate` | `1e-4` | Draft param-group learning rate -- needs to be well above the policy's RL learning rate to track policy drift. |
| `ce_loss_alpha` | `0.1` | Cross-entropy weight against the rollout tokens. |
| `l1_loss_alpha` | `0.9` | Total-variation distillation weight against the policy's raw logits. |
| `confidence_loss_alpha` | `1.0` (dspark) / `0.0` (dflash) | Confidence-head BCE weight; `dflash` has no confidence head, so its default is `0.0`. |
| `loss_decay_gamma` | `4.0` | Exponential per-block-position decay on the loss mask. |
| `train_embed_and_head` | `true` | Train the draft's `embed_tokens`/`lm_head` instead of keeping the checkpoint copies frozen. Megatron backends handle embedding/lm_head ownership differently; see [NVIDIA-NeMo/RL#4691](https://github.com/NVIDIA-NeMo/RL/issues/4691). |

`speculator_type: "eagle3"`:

| Field | Default | Description |
| --- | --- | --- |
| `learning_rate` | `1e-4` | Draft param-group learning rate. |
| `ttt_steps` | `3` | Test-time-training unroll depth. |
| `ttt_step_loss_decay` | `1.0` | Per-unroll-step loss decay factor. |
| `train_embed_and_head` | `true` | Train the draft's `embed_tokens`/`lm_head`. |

Architecture fields (block size, target layer ids, mask token id, aux capture layers, `draft_vocab_size`, d2t/t2d vocab maps, markov/confidence head layout, `norm_before_residual`) are always read from the draft checkpoint's `config.json` -- only training options are set in the recipe.

### Limitations

- Not compatible with `policy.automodel_cfg.sequence_parallel`, `policy.automodel_cfg.lora_cfg.enabled`, or `policy.sequence_packing.enabled`.

## How It Works

Speculative decoding needs a small drafter that stays well-aligned with the serving policy to get useful acceptance rates. A drafter trained once and never updated drifts out of sync as RL moves the policy's distribution, degrading acceptance length over training. Co-training closes that loop: the drafter is trained every step on the same data the policy trains on, and refit alongside the policy so rollout always speculates with an up-to-date drafter.

```text
rollout (policy samples responses)
  -> policy training forward pass
       -> hidden states / logits captured mid-forward (detached)
  -> draft forward: cross-attends captured hidden states,
     distills against the captured policy logits
  -> combined loss: policy_loss + loss_weight * draft_loss
  -> backward, optimizer.step (policy and draft param groups,
     each with its own learning rate)
  -> refit: policy.* AND draft.* weights sync to the vLLM
     generation workers together
  -> next rollout speculates with the updated drafter
```

The policy loss path is unaffected -- draft co-training only adds a second term and captures already-computed intermediate policy tensors along the way.

### Automodel Reuse Boundary

`nemo_rl/models/automodel/draft/` is a thin extension layer over `nemo_automodel.components.speculative.*`. Attention masks and the unchanged helpers are imported from there; the DSpark/DFlash model and loss are local copies whose RL deltas are listed in each file's header, and EAGLE3's per-position KL, loss mask and accuracy counting follow speculators' `kl_div_loss` / `align_for_step`.
EAGLE3's network (attention, decoder layer, embedding, `fc`, `lm_head`) is a direct subclass of Automodel's `LlamaEagle3DraftModel`; NeMo RL does not reimplement the attention math.

What stays local to NeMo RL, and why:

- **RL-shaped teacher signal and normalization.** The teacher is the policy's own live logits/hidden states (not a frozen verifier), anchor sampling respects RL rollout response boundaries instead of pretraining-corpus document boundaries, and loss normalization matches NeMo RL's gradient-accumulation/context-parallel conventions.
- **Training-loop and distributed-topology glue** (`draft/{setup,hidden_capture, runtime,checkpoint}.py`): hooking into the policy's own forward pass to capture teacher hidden states/logits, keeping gradient scaling consistent across microbatches and context parallelism, deterministic anchor sampling across TP replicas, coupled policy+draft checkpointing, and adapting third-party checkpoint formats (speculators, SGLang SpecForge).
- **Wiring the RL main loop** (`nemo_rl/models/automodel/{setup,train}.py`, `nemo_rl/algorithms/loss/wrapper.py`, `nemo_rl/models/policy/{lm_policy,workers/automodel_policy_worker}.py`): building the draft optimizer param group, capturing teacher logits at the right point in the forward pass, combining the loss terms, config validation, and streaming `draft.*` weights through the same refit path as the policy weights.

None of this is available in Automodel's own `Eagle3TrainerModule`, which is built for standalone offline SFT of a drafter, not RL co-training.

## Rollout Speed and Drafter Choice

Speculative decoding only shortens rollouts when the vLLM engine is configured for it, and an online drafter is one of several ways to keep acceptance high. The guidance below comes from GRPO runs (DAPO-Math, and DeepCoder code prompts for the 35B code numbers) and standalone vLLM probes with Qwen3.5-9B and Qwen3.5-35B-A3B, z-lab DFlash drafters (`num_speculative_tokens: 15` unless stated), bf16, H100 80 GB, vLLM 0.29.0. Intervals are 95%; acceptance length (AL) counts the bonus token; step ranges span seeds; 9B tokens/s are per node of 8 GPUs and 35B tokens/s per TP 2 engine. Re-measure at your own per-engine concurrency before relying on a number.

### Engine Settings

| Setting | Recommendation | Measured effect |
| --- | --- | --- |
| `policy.generation.vllm_kwargs.max_num_seqs` | Bound it by the rollouts one engine runs at once. With `draft_sample_method: "probabilistic"`, vLLM keeps a `[max_num_seqs, num_speculative_tokens, vocab]` draft-logits cache that is taken from the KV cache. vLLM's default is `1024` for the synchronous engine on GPUs with at least 70 GiB, such as H100, H200 and B200 (`256` on A100, on GB10 and on smaller GPUs), and `128` for the async engine. | 9B, `64` against `1024`: KV cache 7.44 to 21.09 GiB per GPU; step time -12.5% (-15.7% to -9.2%), generation time -31.4% (-33.9% to -28.8%), 4 of 4 seed pairs, frozen pinned drafter, 24 updates. |
| `policy.generation.vllm_cfg.enforce_eager` | Keep `false` (the default) for speculative engines, and compare draft lengths or other serving options with every engine in the mode you will serve. | 35B, TP 2: 3,529 tokens/s per engine with CUDA graphs against 860 eager at equal AL (5.69 against 5.68), 4.1 times. Comparing 7 eager (1,186 tokens/s) against 15 with graphs kept 15, but with graphs on both, 7 was faster (next row). One probe per engine. |
| `num_speculative_tokens` | Choose it after `max_num_seqs` is bounded, against the KV budget per sequence: a long draft can cap how many sequences vLLM admits. | 35B with CUDA graphs, `max_num_seqs` 64, 24.25 GiB KV: at 15 vLLM ran at most 21 of 32 sequences, and 7 took 30.5% less time per completion token than 15 on math with the warmed drafter (25.0% to 35.7% less) and 20.5% less on code with the pinned drafter (16.1% to 24.7% less; 17.1%, 12.5% to 21.5%, with a code-warmed drafter), all on the base policy. 9B after bounding `max_num_seqs`: step time did not resolve a difference for 7 or 4 against 15 (7: 2.5% shorter, -1.3% to 6.2%), so 15 was kept, although 7's generation time was lower in every pair. |
| `policy.generation.vllm_kwargs.kv_cache_memory_bytes` | Set the same value in every arm you compare, so the drafter's own weights do not change the KV cache between arms. | Fixed KV per arm; no speed-up of its own. |
| `speculative_config.rejection_sample_method` | `"block"` is worth a try. | 35B, warmed drafter, 256 prompts, 4 seeds: AL +0.170 (0.120 to 0.220), time -1.8% (-3.3% to -0.3%). One job, math, base policy; the record's label is "applied in config, not shown in the sampler". |

### Frozen, Warmed or Online Drafter

| Drafter | How | Measured |
| --- | --- | --- |
| None | No `speculative_config`. | 9B step 56.5-58.0 s; generation 3,966-4,542 tokens/s. |
| Frozen pretrained | `policy.generation.vllm_kwargs.speculative_config` only (generation only, as in the [Eagle3 guide](/guides/eagle3-speculative-decoding#generation-only)); keep `policy.generation.vllm_cfg.discard_weights_on_sleep: false`, since sleep level 2 discards a static drafter ([#2646](https://github.com/NVIDIA-NeMo/RL/issues/2646)). | 9B step 44.6-47.4 s; generation 6,789-6,999 tokens/s, at vLLM's default `max_num_seqs` of 1024 (synchronous engine; the other rows' 9B numbers bound it to 64, which alone cut step time by 12.5%). |
| Warmed, then frozen | Train the drafter on the policy's own rollouts with the policy learning rate at `0` for about 96 updates (on 9B, 24 updates gained about half as much), [export it](#exporting-the-trained-drafter) to HF safetensors (`examples/converters/convert_draft_dcp_to_hf.py`) with `--omit-embed-and-head` (as measured), and serve it frozen. | AL over the pretrained drafter: 9B +0.251 (0.190 to 0.311); 35B math +0.2514 (0.2086 to 0.2943), code +0.2886 (0.2254 to 0.3518). 9B step 39.9-41.3 s; generation 9,158-10,046 tokens/s. 35B math 124.7 against 93.0 node-seconds per update without and with the drafter (-25%), code -9%. |
| Online (co-trained, this guide) | `policy.draft.enabled: true` (started from the warmed drafter in these runs). | Online drafter against the same warmed drafter frozen, both served on the online arm's policy at update 288: 9B +0.074 (-0.048 to +0.195); 35B math +0.0580 (-0.0385 to +0.1545), code +0.1230 (-0.0017 to +0.2478). Draft training on 35B math took at least +0.415 s per update (0.388 to 0.443; training and preparation time only). Step-time cost against the warmed frozen drafter on 9B, 35B math and 35B code: "No cost difference shown", which is not evidence of no cost; on 35B code the paired per-token analysis alone read "Online costs more". |

Online co-training gains more when the policy moves further: on 35B math at update 96, with the online drafter started from the pinned checkpoint and the policy learning rate at 4e-6 instead of 1e-6, the online drafter's gain over the warmed frozen one rose by +0.1437 (0.0692 to 0.2182), to +0.169 (0.080 to 0.257). These runs trained every drafter layer with one bidirectional mask, while vLLM serves the z-lab drafters' five sliding-window layers causally with a window, so they may understate what online training can do. Weigh the expected AL gain against the co-training cost and the share of step time spent in generation.

### Draft Learning Rate

Keep the draft `learning_rate` at or below `1e-4` for DFlash with Adam. Over updates 17 to 24 on 9B (one seed each), the online drafter's mean AL over the frozen pretrained drafter was +0.217 (0.126 to 0.308) at `1e-4`, +0.0175 (-0.145 to +0.180) at `3e-4`, and -0.818 (-1.054 to -0.582) at `1e-3`. The policy's learning-rate warm-up also scales the draft parameter group, so a short run may never reach the draft learning rate; check the logged `draft_lr`.

### Measuring Acceptance

Acceptance length across the updates of one run mixes drafter quality with prompt difficulty, so do not read a trend from one run. Compare arms side by side on identical prompts from the same starting checkpoints, or serve each drafter on the same frozen policy checkpoint to separate the drafter from the target.

## Evidence

### Recipe Coverage

Recipes for the Qwen3-8B control arm plus its three drafter siblings, and a Qwen3-30B-A3B-2507-Instruct (EP32) EAGLE3 example, live under `examples/configs/recipes/llm/`:

| Recipe | Drafter |
| --- | --- |
| `grpo-qwen3-8b-4n8g-automodel.yaml` | none |
| `grpo-qwen3-8b-4n8g-automodel-dspark.yaml` | DSpark |
| `grpo-qwen3-8b-4n8g-automodel-dflash.yaml` | DFlash |
| `grpo-qwen3-8b-4n8g-automodel-eagle3.yaml` | EAGLE3 |
| `grpo-qwen3-30ba3b-2507-instruct-4n8g-automodel.yaml` | none |
| `grpo-qwen3-30ba3b-2507-instruct-4n8g-automodel-eagle3.yaml` | EAGLE3 |

The Qwen3-8B dspark/dflash/eagle3 recipes run nightly (`tests/test_suites/llm/grpo-qwen3-8b-4n8g-automodel-{dspark,dflash,eagle3}.sh`, registered in `tests/test_suites/nightly.txt`).

### Results

#### Qwen3-8B: dspark vs. dflash vs. eagle3 vs. no-draft baseline

![Qwen3-8B draft co-training curves](../assets/qwen3-8b-automodel-speculative-decoding.png)

`train/reward` and `validation/accuracy` are basically the same across all four runs, so training a draft alongside the policy isn't costing any policy quality here. The baseline has no drafter, so its `spec_acceptance_length` just sits at 1; dspark and dflash land around 3.5-4, eagle3 around 2. The speedup shows up in `timing/train/generation`: the more of the end-to-end step time that rollout generation accounts for, the bigger the win from speculative decoding.

#### Qwen3-30B-A3B-2507-Instruct (MoE, EP32): eagle3 vs. no-draft baseline

![Qwen3-30B-A3B-2507-Instruct draft co-training curves](../assets/qwen3-30ba3b-2507-automodel-speculative-decoding.png)

Same story on the bigger MoE model. Reward and validation accuracy track the baseline, eagle3's acceptance length settles around 2.3-2.7 against the baseline's flat 1, and generation time is lower for the eagle3 run -- same pattern, the speedup comes from generation, and matters more the longer the response gets.

