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
"""Compatibility shim for Megatron-core's restricted DCP ``.metadata`` unpickler.

Importing ``megatron.core`` swaps the ``pickle`` that torch DCP uses to read
``.metadata`` for a restricted unpickler, process-wide. Its allowlist names
``pathlib.PosixPath``, but Python 3.13 pickles it as ``pathlib._local.PosixPath``,
so every DCP load in that process fails with "Refusing to unpickle disallowed
class", including Automodel checkpoint loads.

Remove this module once the pinned Megatron-LM includes the fix for
https://github.com/NVIDIA/Megatron-LM/issues/10644.
"""

import importlib.abc
import pathlib
import sys
from types import ModuleType

_SAFE_GLOBALS_MODULE = "megatron.core.safe_globals"


def _extend_allowlist(safe_globals: ModuleType) -> None:
    unpickler = getattr(safe_globals, "SafeDCPUnpickler", None)
    if unpickler is None:
        return
    unpickler._SAFE_CLASSES = unpickler._SAFE_CLASSES | {
        (cls.__module__, cls.__name__)
        for cls in (pathlib.PosixPath, pathlib.PurePosixPath)
    }


class _PatchAfterImportFinder(importlib.abc.MetaPathFinder):
    """Extends the allowlist as soon as ``megatron.core.safe_globals`` finishes importing."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _SAFE_GLOBALS_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            spec = find_spec(fullname, path, target) if find_spec else None
            if spec is not None and spec.loader is not None:
                break
        else:
            return None

        loader = spec.loader
        exec_module = loader.exec_module

        def exec_and_patch(module: ModuleType) -> None:
            exec_module(module)
            _extend_allowlist(module)

        loader.exec_module = exec_and_patch
        return spec


def install_dcp_metadata_allowlist_patch() -> None:
    """Apply the allowlist extension now, or right after Megatron-core is first imported."""
    if _SAFE_GLOBALS_MODULE in sys.modules:
        _extend_allowlist(sys.modules[_SAFE_GLOBALS_MODULE])
        return
    if not any(isinstance(f, _PatchAfterImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchAfterImportFinder())
