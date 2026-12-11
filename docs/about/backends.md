# Training and Generation Backends

## Training Backends

NeMo RL supports multiple training backends to accommodate different model sizes and hardware configurations:

- [**Automodel**](https://github.com/NVIDIA-NeMo/Automodel) - Accelerated PyTorch training with improved memory efficiency (PyTorch-native TP, SP, CP, EP, and FSDP2)
- [**Megatron**](https://github.com/NVIDIA-NeMo/Megatron-Bridge) - NVIDIA's high-performance training framework for scaling to large models with 6D parallelisms

The training backend is automatically determined based on your YAML configuration settings. For detailed information on backend selection, configuration, and examples, see the [Training Backends documentation](../design-docs/training-backends.md).

## Generation Backends

NeMo RL supports multiple generation/rollout backends to accommodate different model sizes and hardware configurations:

- [**vLLM**](https://github.com/vllm-project/vllm) - A high-throughput and memory-efficient popular inference and serving engine
- [**TensorRT-LLM**](https://github.com/NVIDIA/TensorRT-LLM) - NVIDIA's high-performance inference engine with async rollouts, online FP8/MXFP8 MoE refit, `nccl_reshard`, NeMo-Gym HTTP serving, and PD disaggregation (see the [TensorRT-LLM Generation Backend guide](../guides/trtllm-generation.md))
- [**SGLang**](https://github.com/sgl-project/sglang) - Fast structured generation and rollout backend
- [**Megatron**](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core/inference) - A high-performance Megatron-native inference backend which eliminates weight conversion between training and inference

For detailed information on backend selection, configuration, and examples, see the [Generation Backends documentation](../design-docs/generation.md).

See [Weight Refit: Choosing a Transport](../guides/refit.md) to select colocated IPC, NCCL, sparse delta, or NIXL checkpoint-engine refit for the configured training and generation backends.
