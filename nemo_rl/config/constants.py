# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Automodel block drafters
BLOCK_DRAFT_ALGOS = ("dspark", "dflash")

# vLLM draft speculators
SPECULATOR_TYPES = ("eagle3", "dflash", "dspark")
MTP_SPECULATIVE_METHODS = ("deepseek_mtp", "mtp")

# vLLM sparse weight refit
VLLM_SPARSE_REFIT_TRANSPORTS = ("vllm_s3_sparse", "vllm_zmq_sparse")

# vLLM KV caches with separately refittable scales
REFITTABLE_FP8_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")

# Native MXFP8 linear kernels
NATIVE_MXFP8_LINEAR_KERNELS = {
    "flashinfer_cutedsl": "FlashInferCutedslMxfp8LinearKernel",
    "flashinfer_trtllm": "FlashInferTrtllmMxfp8LinearKernel",
}

# Native vLLM LoRA refit
NATIVE_LORA_CONFIG_KEY = "nemo_rl_native_lora"
NATIVE_LORA_DTYPE_BY_PRECISION = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
}

# Removed vLLM fp32 LM head override
LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR = "NRL_VLLM_FP32_LM_HEAD"

# SFT v2 policy worker
SFT_V2_WORKER = "nemo_rl.data.energon.sft_worker.SFTMegatronPolicyWorker"

# HTTP statuses retried internally by NeMo-Gym
GYM_RETRY_STATUSES = (429, 500, 502, 503, 504, 520)

# Megatron engine layouts behind Dynamo
MEGATRON_ENGINE_ROLE_KEYS = ("prefill_engine", "decode_engine")

# Megatron refit behind Dynamo
DYNAMO_REFIT_TRANSPORTS = (None, "mcore")
DYNAMO_MCORE_REFIT_BACKENDS = ("nccl", "gloo")
