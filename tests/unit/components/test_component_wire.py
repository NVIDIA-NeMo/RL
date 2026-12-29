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
"""Check what role-API values can cross a network transport, and how."""

import json
import math
from dataclasses import dataclass

import pytest

from nemo_rl.components.api import GeneratorInfo, TrainerInfo
from nemo_rl.components.wire import WireError, decode, encode, encode_error


def _round_trip(value):
    # Through real JSON text, as a transport would carry it.
    return decode(json.loads(json.dumps(encode(value), allow_nan=False)))


def test_json_values_pass_through_unchanged() -> None:
    value = {"a": [1, 2.5, "x", None, True], "b": {"c": []}}
    assert encode(value) == value
    assert _round_trip(value) == value


def test_tuples_and_non_finite_floats_survive() -> None:
    value = {"shape": (2, 3), "nested": [(1, (2,))], "stats": [math.inf, -math.inf]}
    assert _round_trip(value) == value
    assert math.isnan(_round_trip({"x": math.nan})["x"])


def test_integer_keyed_mappings_keep_their_keys() -> None:
    """vLLM logger metrics are keyed by worker index; the keys must stay ints."""
    metrics = {"generation_tokens": {0: [10, 12], 1: [20]}, "empty": {}}
    restored = _round_trip(metrics)
    assert restored == metrics
    assert list(restored["generation_tokens"]) == [0, 1]


def test_allowlisted_dataclasses_round_trip() -> None:
    info = GeneratorInfo(
        backend="vllm",
        model_name="m",
        capabilities=("token_capture",),
        openai_base_urls=("http://a:1/v1", None),
        world_size=4,
        blocks_training=True,
    )
    assert _round_trip(info) == info
    trainer = TrainerInfo(backend="megatron", model_name="m", world_size=8)
    assert _round_trip(trainer) == trainer


def test_kv_batch_meta_and_sender_spec_round_trip() -> None:
    interfaces = pytest.importorskip("nemo_rl.data_plane.interfaces")
    generation = pytest.importorskip("nemo_rl.models.generation.interfaces")
    meta = interfaces.KVBatchMeta(
        partition_id="p", task_name=None, sample_ids=["a", "b"], sequence_lengths=[3, 4]
    )
    assert _round_trip(meta) == meta
    spec = generation.CollectiveSenderSpec(nccl_peer="vllm", buffer_size_bytes=1024)
    assert _round_trip(spec) == spec


def test_refit_layouts_with_torch_types_round_trip() -> None:
    torch = pytest.importorskip("torch")
    layout = {
        "w": (torch.Size([4, 8]), torch.bfloat16),
        "b": (torch.Size([8]), torch.float32),
    }
    restored = _round_trip(layout)
    assert restored == layout
    assert isinstance(restored["w"][0], torch.Size)


def test_values_that_cannot_cross_are_rejected() -> None:
    @dataclass
    class Unlisted:
        x: int

    with pytest.raises(WireError, match="not an allowed wire type"):
        encode(Unlisted(1))
    with pytest.raises(WireError):
        encode(print)
    with pytest.raises(WireError, match="int-keyed"):
        encode({1: "a", "b": 2})
    with pytest.raises(WireError, match="int-keyed"):
        encode({1.5: "a"})
    with pytest.raises(WireError, match="int-keyed"):
        encode({True: "a"})
    with pytest.raises(WireError, match="reserved"):
        encode({"__nemo_rl__": 1})


def test_decoding_never_constructs_unlisted_types() -> None:
    forged = {"__nemo_rl__": "dataclass", "type": "os:system", "fields": {}}
    with pytest.raises(WireError, match="not an allowed wire type"):
        decode(forged)
    with pytest.raises(WireError, match="Unknown wire tag"):
        decode({"__nemo_rl__": "pickle"})


def test_errors_report_type_and_not_implemented() -> None:
    assert encode_error(ValueError("bad"))["type"] == "ValueError"
    assert encode_error(NotImplementedError("no"))["not_implemented"] is True
