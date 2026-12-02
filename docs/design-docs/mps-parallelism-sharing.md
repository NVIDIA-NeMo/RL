# MPS parallelism sharing

Megatron training and inference run in separate processes under CUDA MPS. Each inference GPU also hosts a learner. Training and inference can use different model-parallel layouts and share compatible weights through CUDA IPC.

The shared-weight path depends on [Megatron-LM #9785](https://github.com/NVIDIA/Megatron-LM/pull/9785). To test this pair before the dependency lands in the default submodules, select the following revisions in a source checkout before installing the Megatron worker environment. For an existing container, the workers must import these same sources.

```bash
bridge=3rdparty/Megatron-Bridge-workspace/Megatron-Bridge
git submodule update --init "$bridge"
git -C "$bridge" fetch origin c77206abff695c2af2be9416df857258c0ac1942
git -C "$bridge" checkout --detach c77206abff695c2af2be9416df857258c0ac1942
git -C "$bridge" submodule update --init 3rdparty/Megatron-LM
core="$bridge/3rdparty/Megatron-LM"
git -C "$core" fetch origin refs/pull/9785/head
git -C "$core" checkout --detach FETCH_HEAD
```

## GPU placement and scheduling

The eight-GPU Nano recipe uses TP1/EP4 for both roles. By default, all eight GPUs run both processes. To train on all eight and run one four-GPU inference group, use

```bash
bash examples/run_nemotron_nano_mps.sh 'policy.generation.colocated.num_inference_gpus=4'
```

The learner uses the full training allocation. Set `policy.generation.colocated.num_inference_gpus` to run inference on the first N of those GPUs in topology order. For example, a count of 8 in a 16-GPU allocation runs training on all 16 and inference on eight. The count must fit complete inference model-parallel groups. The conventional disjoint setup uses its existing resource split.

The Nano recipe gives both roles full SM access (`engine_sm_fraction: 0.0`). Under contention it favors inference by running its MPS client at normal priority (`0`) and the learner at below-normal priority (`1`). These are CUDA scheduling hints. Set either priority independently at launch. For example, to give both clients normal priority:

```bash
bash examples/run_nemotron_nano_mps.sh \
    policy.generation.colocated.learner_mps_priority=0 \
    policy.generation.colocated.inference_mps_priority=0
```

Each setting applies to every worker of that role, including under partial colocation. An unset priority inherits the worker environment. With the default `mps_percentage` backend a positive `engine_sm_fraction` caps the learner at the complementary percentage and leaves inference uncapped. Startup verifies uncapped learner registration with the MPS daemon.

Set inference parallelism in `policy.generation.mcore_generation_config`. Inference requires CP1 and PP1. The `inference_optimized` experts require ETP1, and TP greater than one requires sequence parallelism with that implementation. Training CP greater than one requires `policy.sequence_packing.enabled: true` and `policy.megatron_cfg.use_fused_linear_logprobs: false`. Changing inference TP also changes data parallelism and aggregate rollout capacity. Streaming GRPO fits dispatches to the learner’s data-parallel and microbatch sizes. Forest training pads execution rows within each prompt group.

## Publishing learner weights to inference

With `refit_transport: ipc` and `engine_weights: shared`, each inference worker opens its paired learner’s weight handles before CUDA graph capture. Megatron’s global tensor names and logical shard coordinates determine how each inference tensor gets its weights.

| Inference tensor | How it receives updated weights |
|---|---|
| Complete contiguous local parameter with matching dtype | Reads learner memory directly |
| Compatible packed expert stack | Reads the learner’s packed experts directly |
| Local strided view or packed fragments | Copies into existing inference storage |
| Any part of the destination shard belongs to another learner rank | Learner ranks assemble the whole shard in engine-owned storage using NCCL. For mixed precision, the engine receives in learner dtype and casts into its live weight. |
| Persistent buffer | Refreshes the engine’s private copy |

Inference pauses and drains active GPU work before the optimizer writes shared parameters. It resumes after every engine rank completes its copies and refreshes derived caches. If inference repacks a private tensor, its learner imports the replacement handle before the next transfer. A change to exported learner storage stops publication. Learners release imported buffers before their inference owners shut down.

Where dense and expert ownership permit it, the planner reorders ranks to keep aligned TP/ETP/EP increases local, including across CP replicas. Otherwise it retains the normal placement. Cross-rank destinations use Megatron’s point-to-point transfer schedule with the original TP coordinates and task and batch IDs. Every learner joins the communicator, including learner-only GPUs and ranks with no transfers.

NeMo RL pauses inference, coordinates workers and publishes each new policy version. Megatron Core’s `megatron.core.resharding.coresident` module plans shard transfers, maps CUDA IPC storage and refreshes inference tensors in place. Both roles require a Core build with that module. At publication the dynamic inference engine advances the prefix-cache epoch for new requests. Requests with live KV retain their existing prefix salt. When stale multimodal embeddings are disabled, the engine invalidates the vision cache and refreshes live vision request data.

## Validation and limits

| Coverage | Result |
|---|---|
| CPU at NeMo RL `93770197` | 1,449 tests passed on stock Core `e0a4bfed`. Seven GPU cases and one optional NeMo Gym case skipped. Sixty focused placement, scheduling, port and refit tests passed on both that pin and Core `a463e854`, including coverage of the 16-learner/eight-inference placement. |
| Distributed component tests | Twelve layouts on four ranks completed two publications each. Separate-process IPC tests checked values and storage lifetime in both TP2-to-TP4 and TP4-to-TP2 directions, including clean teardown. |
| Eight-GPU Nano Math GRPO at NeMo RL `8af83078` | Training TP4/CP2/EP4/ETP1, inference TP2/CP1/EP4/ETP1, PP1 for both. Concurrent inference CUDA graphs, sequence packing and a GPU-only optimizer completed three updates with 192 accepted sequences, finite nonzero gradients, mixed-sign advantages and four weight publications. Both nodes completed process cleanup without IPC or NCCL teardown warnings. |

The full-model run used Core `3e95097b` with fixes for two MTP prefill helpers, per-forward MoE metadata, partial-destination planning and NCCL communicator initialization. It qualified functional execution for that layout. Full-model per-tensor parity, convergence and throughput require separate measurements. Earlier Ultra training CP8 to inference CP1 evidence uses matching TP. Training ETP greater than one, training PP and changed-EP full-model layouts still need GPU qualification.

The implementation supports one model chunk per worker. A matching dtype permits zero-copy sharing. Floating-point tensors with different learner and inference dtypes are copied into inference storage at its existing precision. It rejects virtual pipeline chunks, GTP rematerialization and quantized refit storage.

### Elastic learner width during streaming GRPO

Set `policy.generation.colocated.elastic_learner=true` on a co-resident Megatron SingleController run with streaming chunks. The first update and the chunk expected to finish each policy batch use the full learner. On earlier chunks with outstanding rollouts, the controller polls the inference workers for GPUs with active requests. The learner can leave up to half its data-parallel replicas idle, prioritizing groups that share GPUs with active inference. If the sample count does not admit a narrower placement at the training microbatch size, the chunk uses its ordinary width.

The scheduler matches devices by GPU UUID and keeps each dense TP/CP replica and every expert collective together. All learner ranks retain their optimizer shards and participate in the update. With overlapping parameter gather enabled, the workers materialize parameters together before uneven forward/backward work. The supported path uses BF16 or FP32 Megatron DDP, one pipeline stage and static context parallelism. Global router statistics, generalized TP weight rematerialization and low-precision amax collectives can require cross-replica participation during forward/backward and are excluded.
