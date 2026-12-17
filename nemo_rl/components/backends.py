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
"""Builders for NeMo-RL's built-in backends, registered by name in the registry.

A builder has the signature ``build(config, cluster, tokenizer) -> backend``:
``config`` is the resolved recipe (a ``MasterConfig``), ``cluster`` the
component's own ``RayVirtualCluster`` and ``tokenizer`` the policy tokenizer.
The returned object implements the role API, directly or through the shims in
:mod:`nemo_rl.components.local`, and is shut down with ``shutdown()``. A
separately packaged backend provides a builder of the same shape.
"""

from __future__ import annotations

from typing import Any


def build_vllm_generator(config: Any, cluster: Any, tokenizer: Any) -> Any:
    """Build the vLLM generation backend the recipe describes."""
    backend = config.policy["generation"]["backend"]
    if backend != "vllm":
        raise ValueError(
            f"The vllm builder cannot build generation backend {backend!r}"
        )
    # The backend framework loads only in the component that serves it.
    from nemo_rl.runtime.generation import build_generation

    generation, _ = build_generation(cluster, config, tokenizer=tokenizer)
    return generation
