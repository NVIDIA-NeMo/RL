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
"""Find a role's backend implementation by name without importing it early.

A backend is named by an import reference, ``"package.module:attribute"``,
whose object constructs the role implementation; the component host defines
its call arguments. References come from three places:

* NeMo-RL's built-in backends (:data:`BUILTIN_BACKENDS`);
* installed packages, through the ``nemo_rl.generator_backends`` entry-point
  group, so a separately packaged backend needs no change to NeMo-RL;
* :func:`register_backend`, for code loaded at runtime.

A name may resolve to only one reference. Nothing is imported until
:func:`load_backend`, so a component image needs only its own backend.

Only the generator role has backends: the component host serves no other role
yet, so a trainer registry would have no caller.
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Any

from nemo_rl.components.api import Role

ENTRY_POINT_GROUPS: dict[Role, str] = {
    "generator": "nemo_rl.generator_backends",
}

# Builders for NeMo-RL's own backends; see nemo_rl.components.backends.
BUILTIN_BACKENDS: dict[Role, dict[str, str]] = {
    "generator": {"vllm": "nemo_rl.components.backends:build_vllm_generator"},
}

_RUNTIME_BACKENDS: dict[Role, dict[str, str]] = {"generator": {}}


def _check_role(role: str) -> Role:
    if role not in ENTRY_POINT_GROUPS:
        raise ValueError(
            f"Unknown component role {role!r}; expected {sorted(ENTRY_POINT_GROUPS)}"
        )
    return role  # type: ignore[return-value]


def _check_reference(reference: str) -> None:
    module, sep, attribute = reference.partition(":")
    if not module or not sep or not attribute:
        raise ValueError(
            f"Backend reference {reference!r} must look like 'package.module:attribute'"
        )


def register_backend(role: Role, name: str, reference: str) -> None:
    """Register a backend for this process.

    Re-registering a name with the same reference is a no-op; a different
    reference for an existing name is rejected rather than silently replaced.
    """
    role = _check_role(role)
    _check_reference(reference)
    existing = backend_references(role).get(name)
    if existing is not None and existing != reference:
        raise ValueError(
            f"{role} backend {name!r} is already registered as {existing!r}"
        )
    _RUNTIME_BACKENDS[role][name] = reference


def backend_references(role: Role) -> dict[str, str]:
    """Return every known backend name for a role with its import reference."""
    role = _check_role(role)
    references: dict[str, str] = {}
    sources: list[tuple[str, dict[str, str]]] = [
        ("built-in", BUILTIN_BACKENDS[role]),
        (
            f"entry point group {ENTRY_POINT_GROUPS[role]!r}",
            {ep.name: ep.value for ep in entry_points(group=ENTRY_POINT_GROUPS[role])},
        ),
        ("runtime registration", _RUNTIME_BACKENDS[role]),
    ]
    for source, entries in sources:
        for name, reference in entries.items():
            if name in references and references[name] != reference:
                raise ValueError(
                    f"{role} backend {name!r} from {source} ({reference!r}) conflicts "
                    f"with {references[name]!r}"
                )
            references[name] = reference
    return references


def load_backend(role: Role, name: str) -> Any:
    """Import and return the object registered for a role's backend name."""
    references = backend_references(role)
    reference = references.get(name)
    if reference is None:
        raise ValueError(
            f"No {role} backend named {name!r}; available: {sorted(references) or 'none'}"
        )
    _check_reference(reference)
    module_name, _, attribute = reference.partition(":")
    target: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        target = getattr(target, part)
    return target
