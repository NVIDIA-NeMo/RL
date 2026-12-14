# Train DFlash, DSpark, and LiLiCorr Online

DFlash, DSpark, and LiLiCorr are block-parallel speculative decoders. NeMo RL
trains any of these draft models with a Megatron policy. It then refits both models into vLLM for
rollout generation.

This guide covers the supported online co-training path. For GRPO setup, see
the [GRPO guide](grpo.md). For the Eagle3 workflow, which has different packing
constraints, see [Train with Eagle3 Speculative Decoding](eagle3-speculative-decoding.md).

## Supported Topologies

Use one of the layouts below. NeMo RL rejects unsupported layouts before
training.

| Component | Supported configuration |
| --- | --- |
| Training backend | Megatron Core |
| Target tensor parallelism | TP2 is the tested layout. Other TP sizes must divide the draft dimensions. |
| Target pipeline parallelism | PP1 with no virtual pipeline parallelism |
| Target context parallelism | CP1, CP2, or CP4 |
| Sequence packing | Optional at CP1; required at CP2 and CP4 |
| Target sequence parallelism | Supported only with sequence packing |
| DFlash/DSpark body sequence parallelism | Disabled |
| Generation topology | CP1 and PP1 |

Set `use_fused_linear_logprobs: false`. CP2 and CP4 need sequence packing.
`examples/run_grpo.py` supports them with synchronous and async GRPO.

## Configure DFlash

The `target_hidden_state_layer_ids` key selects the Megatron draft provider.
Without this key, `speculator_type: dflash` or `dspark` selects the Automodel
provider. Refer to [Automodel Speculative Decoding](automodel-speculative-decoding.md).

The repository includes a one-node Qwen3-8B recipe at
`examples/configs/recipes/llm/grpo-qwen3-8b-1n4g-megatron-tp2cp2-pack-dflash.yaml`.
The core DFlash configuration is:

```yaml
policy:
  model_name: Qwen/Qwen3-8B
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 2
    pipeline_model_parallel_size: 1
    context_parallel_size: 1
    sequence_parallel: false
    use_fused_linear_logprobs: false
  automodel_cfg:
    enabled: false
  sequence_packing:
    enabled: false
  draft:
    speculator_type: dflash
    enabled: true
    model_name: z-lab/Qwen3-8B-DFlash-b16
    loss_weight: 1.0
    gamma: 5
    anchors_per_sample: 2
    mask_token_id: 151669
    target_hidden_state_layer_ids: [1, 9, 17, 25, 33]
    num_layers: 5
    seed: 13
    vocab_tile_size: 256
    position_decay: 1.0
    max_cp_boundary_exclusion_fraction: 0.25
  generation:
    backend: vllm
    vllm_kwargs:
      speculative_config:
        method: dflash
        model: ${policy.draft.model_name}
        num_speculative_tokens: ${policy.draft.gamma}
        draft_tensor_parallel_size: 1
```

`gamma` is the number of masked speculative positions after the anchor, so a
training block contains `gamma + 1` positions. `anchors_per_sample` controls how
many training blocks are sampled from each logical sequence. Blocks never cross
packed sample boundaries.

## Configure DSpark

DSpark uses the same block-parallel body and adds a Markov head plus an optional
confidence head. Use `block_size`, not the DFlash-only `gamma` field:

```yaml
policy:
  model_name: Qwen/Qwen3-8B
  megatron_cfg:
    enabled: true
    tensor_model_parallel_size: 2
    pipeline_model_parallel_size: 1
    context_parallel_size: 1
    sequence_parallel: false
    use_fused_linear_logprobs: false
  automodel_cfg:
    enabled: false
  sequence_packing:
    enabled: false
  draft:
    speculator_type: dspark
    enabled: true
    model_name: deepseek-ai/dspark_qwen3_8b_block7
    model_revision: 03326e5043815da1f81b109078b2889737c26017
    loss_weight: 1.0
    block_size: 7
    anchors_per_sample: 2
    mask_token_id: 151669
    target_hidden_state_layer_ids: [1, 9, 17, 25, 33]
    num_layers: 5
    markov_rank: 256
    markov_head_type: vanilla
    confidence_enabled: true
    confidence_with_markov: true
    ce_loss_weight: 0.1
    tv_loss_weight: 0.9
    confidence_loss_weight: 1.0
    loss_decay_gamma: 4.0
  generation:
    backend: vllm
    vllm_kwargs:
      speculative_config:
        method: dspark
        model: ${policy.draft.model_name}
        revision: ${policy.draft.model_revision}
        num_speculative_tokens: ${policy.draft.block_size}
        draft_tensor_parallel_size: 1
```

DSpark online training uses the live target vocabulary and target-owned
embedding/output weights. Omit `draft_vocab_size`, or set it to exactly the
target vocabulary size. A different draft vocabulary is rejected because the
online remapping path is not supported.

## Configure LiLiCorr

LiLiCorr co-trains a pretrained LiLiCorr drafter: a DFlash backbone plus a
candidate reranker. It runs on the Megatron backend only. Its keys differ from
DFlash as follows (`LiLiCorrDraftConfig`):

| Key | Meaning |
|---|---|
| `speculator_type` | `lilicorr` |
| `model_name` | The released drafter checkpoint. `gamma`, `mask_token_id` and `target_hidden_state_layer_ids` are read from its `config.json` when unset. |
| `num_layers` | Only checked against the checkpoint; the depth comes from the checkpoint. |
| `learning_rate` | Sets the draft optimizer learning rate when `optimizer` is unset. |
| `anchors_per_sample` | Anchor blocks per sample (default `64`). |
| `reranker_ce_alpha` | Weight of the reranker lattice NLL relative to the backbone loss (default `1.0`). The lattice term is normalized with the backbone's global draft denominator, so with every block fully in the loss it is `alpha` times the per-block mean NLL, on every training path. |

vLLM serves a LiLiCorr drafter under the `dflash` speculative method:

```yaml
policy:
  draft:
    speculator_type: lilicorr
    enabled: true
    model_name: /path/to/lilicorr-drafter
  generation:
    vllm_kwargs:
      speculative_config:
        method: dflash
        model: ${policy.draft.model_name}
        num_speculative_tokens: 7
```

With `policy.generation.real_quant: true` the policy can be NVFP4 while the
drafter stays BF16: real-quant refit streams the drafter's BF16 weights after the
ModelOpt groups.

## Enable Packed Context Parallel Training

The following command runs the DFlash recipe with TP2 and CP4 on eight training
GPUs. It enables sequence packing and target sequence parallelism. Colocated
vLLM generation uses CP1 and PP1.

```bash
uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen3-8b-1n4g-megatron-tp2cp2-pack-dflash.yaml \
  policy.megatron_cfg.tensor_model_parallel_size=2 \
  policy.megatron_cfg.pipeline_model_parallel_size=1 \
  policy.megatron_cfg.context_parallel_size=4 \
  policy.megatron_cfg.sequence_parallel=true \
  policy.sequence_packing.enabled=true \
  policy.make_sequence_length_divisible_by=16
```

For TP2 x CP2, set `context_parallel_size=2` and
`make_sequence_length_divisible_by=8`. Set the latter to a multiple of
`2 * TP * CP`. Keep packing enabled for CP2 or CP4. Target sequence
parallelism is optional with packing, but requires packing when enabled.

Packed sequences carry sample IDs and sequence boundaries. NeMo RL uses them
to reconstruct target sequence-parallel captures, gather projected key/value
tensors across CP, and assign each draft window to one CP rank. Do not add
layout fields to the input data.

## Loss, Diagnostics, and Optimizer Settings

The total objective is the policy loss plus `policy.draft.loss_weight` times the
provider-specific draft loss. NeMo RL logs the normalized value as
`train/draft_loss`.

Set `policy.draft.update_probe_enabled=true` for a short diagnostic run. Before
the optimizer step, NeMo RL records the draft gradient norm and a checksum of
the draft parameters. After the step, NeMo RL calculates the checksum again. If
the draft has a gradient and the parameters do not change, NeMo RL raises an
error. A step with a zero draft gradient passes. This occurs when the step has
no eligible draft windows. On that step, optimizer momentum and weight decay can
still change the parameters. NeMo RL does not do the check on a step that the
optimizer skips. The probe does not detect a draft that never trains. For that
check, make sure that `train/draft_loss` stays above zero. The DFlash and
DSpark nightly tests check this value. Disable the probe for ordinary training.

To use a separate learning-rate schedule for draft parameters, set:

```yaml
policy:
  draft:
    optimizer:
      lr: 1.0e-5
      min_lr: 1.0e-6
      weight_decay: 0.01
```

If `optimizer` is `null`, DFlash and DSpark draft parameters use the policy optimizer settings. LiLiCorr instead uses `policy.draft.learning_rate` (default `1.0e-4`) as its draft learning rate.

## Checkpoint and Refit Behavior

- `policy.draft.model_name` initializes the trainer-owned draft model.
- Training checkpoints include the draft model and its optimizer state when
  draft training is enabled.
- `policy.generation.vllm_kwargs.speculative_config.model` initializes the vLLM
  drafter before the first refit.
- Each successful refit updates both target and draft weights. The generation
  `method` must match `policy.draft.speculator_type`.
- DFlash and DSpark generation requires PP1. Keep generation CP at 1 even when
  policy training uses CP2 or CP4.

## Common Configuration Errors

- `context_parallel_size > 1` with packing disabled
- target sequence parallelism with packing disabled
- target TP that does not divide the draft dimensions (attention heads, KV
  heads, hidden size, intermediate size, and vocabulary), or training PP/virtual
  PP greater than 1
- generation CP or PP greater than 1
- `use_fused_linear_logprobs=true`
- a generation method that does not match the training speculator
- `gamma` in a DSpark block or `block_size` in a DFlash block
- a DSpark `draft_vocab_size` different from the live target vocabulary

NeMo RL rejects these combinations during configuration or worker setup.
