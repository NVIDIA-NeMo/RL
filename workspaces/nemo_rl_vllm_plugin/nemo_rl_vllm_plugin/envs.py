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

"""Names of the env vars that turn the plugin's features on.

vLLM calls ``register()`` before any engine config exists, so env vars are the only
switches it can read. NeMo RL sets them from its config and forwards them to vLLM's Ray
workers; an external vLLM server sets them in its environment.
"""

# Opt-in feature: deferred-capture nsight profiling of vLLM's inner workers.
NSYS_WORKER_PATTERNS = "NRL_NSYS_WORKER_PATTERNS"

# Opt-in feature ("1"): one compile-cache folder per GPU. NeMo RL sets it when
# persistent compile caches are on (nemo_rl/utils/compile_cache.py).
COMPILE_CACHE_PER_DEVICE = "NRL_VLLM_COMPILE_CACHE_PER_DEVICE"

# Opt-in feature (the fp8 config as JSON): fp8 refit. NeMo RL sets it when
# vllm_cfg.precision is "fp8" (nemo_rl/models/generation/vllm/quantization/fp8.py).
FP8_CONFIG = "NRL_VLLM_FP8_CONFIG"

# Opt-in feature ("1"): keep a co-trained drafter's embed_tokens/lm_head its own.
# NeMo RL sets it for full-stream draft co-training
# (nemo_rl/models/generation/vllm/draft_utils.py).
DRAFT_DISABLE_MODULE_SHARING = "NRL_DRAFT_DISABLE_MODULE_SHARING"
