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
"""JSON encoding of role-API inputs and results for network transports.

Plain JSON values pass through. A few non-JSON values the role APIs carry are
tagged objects: tuples, non-finite floats, integer-keyed mappings (per-worker
metrics), ``torch.dtype`` / ``torch.Size`` (refit layouts) and dataclasses from
an explicit allowlist. Nothing outside the
allowlist is imported or constructed when decoding, and anything that is not
encodable (tensors, callables, Ray handles) is rejected rather than pickled.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from typing import Any

PROTOCOL = "nemo-rl-component-v1"

_TAG = "__nemo_rl__"

# Dataclasses that may cross a transport, as "module:QualifiedName".
WIRE_DATACLASSES: set[str] = {
    "nemo_rl.components.api:ComponentInfo",
    "nemo_rl.components.api:GeneratorInfo",
    "nemo_rl.components.api:TrainerInfo",
    "nemo_rl.models.generation.interfaces:CollectiveSenderSpec",
    "nemo_rl.data_plane.interfaces:KVBatchMeta",
}


class WireError(TypeError):
    """A value cannot be carried by a network transport."""


def _reference(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def encode(value: Any) -> Any:
    """Return a JSON-compatible form of ``value``."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {_TAG: "float", "value": repr(value)}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            if _TAG in value:
                raise WireError(f"Mapping key {_TAG!r} is reserved")
            return {key: encode(item) for key, item in value.items()}
        if all(isinstance(key, int) and not isinstance(key, bool) for key in value):
            # Per-worker series (vLLM logger metrics) are keyed by worker index;
            # JSON would turn those keys into strings.
            return {
                _TAG: "intdict",
                "items": [[key, encode(item)] for key, item in value.items()],
            }
        raise WireError("Only str- or int-keyed mappings can cross a transport")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        reference = _reference(type(value))
        if reference not in WIRE_DATACLASSES:
            raise WireError(f"{reference} is not an allowed wire type")
        return {
            _TAG: "dataclass",
            "type": reference,
            "fields": {
                field.name: encode(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    torch_form = _encode_torch(value)
    if torch_form is not None:
        return torch_form
    # torch.Size is a tuple subclass, so tuples come after the torch check.
    if isinstance(value, tuple):
        return {_TAG: "tuple", "items": [encode(item) for item in value]}
    raise WireError(f"{type(value).__qualname__} cannot cross a transport")


def _encode_torch(value: Any) -> dict[str, Any] | None:
    module = type(value).__module__
    if not module.startswith("torch"):
        return None
    import torch

    if isinstance(value, torch.dtype):
        return {_TAG: "torch.dtype", "name": str(value).removeprefix("torch.")}
    if isinstance(value, torch.Size):
        return {_TAG: "torch.Size", "dims": list(value)}
    return None


def decode(value: Any) -> Any:
    """Invert :func:`encode`."""
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    tag = value.get(_TAG)
    if tag is None:
        return {key: decode(item) for key, item in value.items()}
    if tag == "float":
        return float(value["value"])
    if tag == "tuple":
        return tuple(decode(item) for item in value["items"])
    if tag == "intdict":
        return {int(key): decode(item) for key, item in value["items"]}
    if tag == "torch.dtype":
        import torch

        dtype = getattr(torch, value["name"], None)
        if not isinstance(dtype, torch.dtype):
            raise WireError(f"Unknown torch dtype {value['name']!r}")
        return dtype
    if tag == "torch.Size":
        import torch

        return torch.Size(value["dims"])
    if tag == "dataclass":
        reference = value["type"]
        if reference not in WIRE_DATACLASSES:
            raise WireError(f"{reference} is not an allowed wire type")
        module, _, name = reference.partition(":")
        cls: Any = importlib.import_module(module)
        for part in name.split("."):
            cls = getattr(cls, part)
        return cls(**{key: decode(item) for key, item in value["fields"].items()})
    raise WireError(f"Unknown wire tag {tag!r}")


def encode_error(error: BaseException) -> dict[str, Any]:
    """Describe an operation's exception for the caller."""
    return {
        "type": type(error).__qualname__,
        "module": type(error).__module__,
        "message": str(error),
        "not_implemented": isinstance(error, NotImplementedError),
    }
