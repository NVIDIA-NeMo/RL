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
"""Backend-independent names for safe Torch storage deserialization."""

import io
from typing import Any, Callable

import torch


def safe_load_from_bytes(data: bytes) -> Any:
    """Rebuild a Torch storage without importing a training backend.

    Megatron installs this same weights-only loader under its own module name.
    Pickled CPU tensors then require Megatron in the receiving process, including
    inference workers. Keep its safety behavior under a shared application path.
    """
    return torch.load(io.BytesIO(data), weights_only=True)


def _reduce_storage(
    storage: torch.storage.TypedStorage,
) -> tuple[Callable[[bytes], Any], tuple[Any, ...]]:
    # Keep Torch's encoding, replacing only the training-specific loader path.
    _, arguments = storage.__reduce__()
    return safe_load_from_bytes, arguments


def register_ray_storage_serialization() -> None:
    """Use shared storage loaders for Ray while preserving checkpoint pickling."""
    import ray.cloudpickle

    ray.cloudpickle.CloudPickler.dispatch_table[torch.storage.TypedStorage] = (
        _reduce_storage
    )
