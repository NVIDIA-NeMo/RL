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
"""Compatibility shim for Megatron-core's restricted DCP ``.metadata`` unpickler."""

import pathlib


def allow_pathlib_in_mcore_dcp_metadata() -> None:
    """Let Megatron-core's restricted DCP ``.metadata`` unpickler accept this Python's path classes.

    The allowlist names ``pathlib.PosixPath``, but Python 3.13 pickles it as
    ``pathlib._local.PosixPath``, so loading any DCP checkpoint fails with
    "Refusing to unpickle disallowed class". Safe to call more than once.
    """
    from megatron.core import safe_globals

    unpickler = getattr(safe_globals, "SafeDCPUnpickler", None)
    if unpickler is None:
        return
    unpickler._SAFE_CLASSES = unpickler._SAFE_CLASSES | {
        (cls.__module__, cls.__name__)
        for cls in (pathlib.PosixPath, pathlib.PurePosixPath)
    }
