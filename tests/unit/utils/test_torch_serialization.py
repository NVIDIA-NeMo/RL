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
"""Check backend-independent tensor pickles and weights-only loading."""

import io
import pickle

import pytest
import ray.cloudpickle as cloudpickle
import torch

from nemo_rl.utils.torch_serialization import (
    register_ray_storage_serialization,
    safe_load_from_bytes,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_cpu_tensor_pickle_uses_shared_storage_loader(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    monkeypatch.setattr(
        cloudpickle.CloudPickler,
        "dispatch_table",
        dict(cloudpickle.CloudPickler.dispatch_table),
    )
    register_ray_storage_serialization()
    value = torch.arange(6, dtype=dtype).reshape(2, 3)
    payload = cloudpickle.dumps(value)
    assert b"nemo_rl.utils.torch_serialization" in payload
    assert b"megatron" not in payload
    restored = pickle.loads(payload)
    torch.testing.assert_close(restored, value)


class UnsupportedCheckpointValue:
    pass


def test_storage_loader_keeps_weights_only_restrictions() -> None:
    stream = io.BytesIO()
    torch.save(UnsupportedCheckpointValue(), stream)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        safe_load_from_bytes(stream.getvalue())


def test_ray_registration_preserves_checkpoint_storage_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cloudpickle.CloudPickler,
        "dispatch_table",
        dict(cloudpickle.CloudPickler.dispatch_table),
    )
    original = torch.storage._load_from_bytes
    register_ray_storage_serialization()
    assert torch.storage._load_from_bytes is original
    value = torch.arange(3)
    payload = pickle.dumps(value)
    assert b"nemo_rl.utils.torch_serialization" not in payload
    torch.testing.assert_close(pickle.loads(payload), value)
