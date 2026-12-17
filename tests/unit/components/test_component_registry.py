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
"""Check backend lookup across built-in, packaged and runtime registrations."""

import os.path
from importlib.metadata import EntryPoint

import pytest

from nemo_rl.components import registry


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "BUILTIN_BACKENDS", {"generator": {}})
    monkeypatch.setattr(registry, "_RUNTIME_BACKENDS", {"generator": {}})
    monkeypatch.setattr(registry, "entry_points", lambda group: [])


def test_runtime_registration_loads_lazily() -> None:
    registry.register_backend("generator", "example", "os.path:join")
    assert registry.backend_references("generator") == {"example": "os.path:join"}
    assert registry.load_backend("generator", "example") is os.path.join


def test_dotted_attributes_resolve() -> None:
    registry.register_backend("generator", "example", "os:path.join")
    assert registry.load_backend("generator", "example") is os.path.join


def test_only_servable_roles_have_backends() -> None:
    """The host serves generators only, so a trainer backend would never be loaded."""
    with pytest.raises(ValueError, match="Unknown component role 'trainer'"):
        registry.register_backend("trainer", "example", "os.path:join")
    with pytest.raises(ValueError, match="Unknown component role 'trainer'"):
        registry.backend_references("trainer")


def test_packaged_backends_come_from_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packaged = EntryPoint(
        name="byo", value="os.path:basename", group="nemo_rl.generator_backends"
    )
    monkeypatch.setattr(
        registry,
        "entry_points",
        lambda group: [packaged] if group == "nemo_rl.generator_backends" else [],
    )
    assert registry.load_backend("generator", "byo") is os.path.basename


def test_a_name_cannot_resolve_to_two_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry.BUILTIN_BACKENDS["generator"]["vllm"] = "os.path:join"
    registry.register_backend("generator", "vllm", "os.path:join")  # same: no-op
    with pytest.raises(ValueError, match="already registered"):
        registry.register_backend("generator", "vllm", "os.path:basename")

    packaged = EntryPoint(
        name="vllm", value="os.path:basename", group="nemo_rl.generator_backends"
    )
    monkeypatch.setattr(registry, "entry_points", lambda group: [packaged])
    with pytest.raises(ValueError, match="conflicts"):
        registry.load_backend("generator", "vllm")


def test_errors_name_the_role_and_available_backends() -> None:
    registry.register_backend("generator", "example", "os.path:join")
    with pytest.raises(ValueError, match=r"available: \['example'\]"):
        registry.load_backend("generator", "missing")
    with pytest.raises(ValueError, match="Unknown component role"):
        registry.backend_references("critic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="package.module:attribute"):
        registry.register_backend("generator", "bad", "no_attribute")
