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

from collections.abc import Mapping, Sequence
from typing import Any

import torch

_FUSED_DTYPES = {
    f"{projection}_{field}": dtype
    for projection in ("w13", "w2")
    for field, dtype in (
        ("weight", torch.uint8),
        ("weight_scale", torch.float8_e4m3fn),
        ("weight_scale_2", torch.float32),
        ("input_scale", torch.float32),
    )
}


def is_fused_nvfp4_moe_batch(
    names: Sequence[str], state_dict_info: Mapping[str, tuple[Any, torch.dtype]]
) -> bool:
    """Return whether the names form a complete fused expert batch.

    The refit manifest distinguishes fused NVFP4 from other formats that
    share some of its checkpoint names. All eight tensors for a fused
    module must reach the native vLLM loader in one call.
    """
    for name in names:
        prefix, _, field = name.rpartition(".")
        if field not in _FUSED_DTYPES or (
            prefix != "experts" and not prefix.endswith(".experts")
        ):
            continue
        expected = {
            f"{prefix}.{field}": dtype for field, dtype in _FUSED_DTYPES.items()
        }
        if any(
            key not in state_dict_info or state_dict_info[key][1] != dtype
            for key, dtype in expected.items()
        ):
            continue
        if len(names) == len(expected) and set(names) == expected.keys():
            return True
        raise ValueError(
            f"Fused NVFP4 MoE refit batch for {prefix} must contain exactly its "
            "eight checkpoint tensors"
        )
    return False
