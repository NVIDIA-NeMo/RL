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

import importlib
import io
import pickle
import sys
from pathlib import Path

import pytest

from nemo_rl.models.megatron import dcp_metadata

_FAKE_SAFE_GLOBALS = """
import pickle

class SafeDCPUnpickler(pickle.Unpickler):
    _SAFE_CLASSES = frozenset({("pathlib", "PosixPath"), ("pathlib", "PurePosixPath")})

    def find_class(self, module, name):
        if (module, name) not in self._SAFE_CLASSES:
            raise pickle.UnpicklingError(f"Refusing to unpickle {module}.{name}")
        return super().find_class(module, name)
"""


@pytest.fixture
def fake_safe_globals(monkeypatch, tmp_path):
    """A stand-in for megatron.core.safe_globals under a name nothing else imports."""
    pkg = tmp_path / "fake_mcore"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "safe_globals.py").write_text(_FAKE_SAFE_GLOBALS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(dcp_metadata, "_SAFE_GLOBALS_MODULE", "fake_mcore.safe_globals")
    # nemo_rl's own import already installed a finder; start from none.
    monkeypatch.setattr(
        sys,
        "meta_path",
        [
            f
            for f in sys.meta_path
            if not isinstance(f, dcp_metadata._PatchAfterImportFinder)
        ],
    )
    for name in ("fake_mcore", "fake_mcore.safe_globals"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return "fake_mcore.safe_globals"


def _loads_this_pythons_path(safe_globals) -> bool:
    payload = pickle.dumps(Path("/ckpt/__0_0.distcp"))
    try:
        safe_globals.SafeDCPUnpickler(io.BytesIO(payload)).load()
    except pickle.UnpicklingError:
        return False
    return True


@pytest.mark.parametrize("imported_first", [False, True])
def test_allowlist_is_extended_whichever_side_imports_first(
    fake_safe_globals, imported_first
):
    if imported_first:
        importlib.import_module(fake_safe_globals)
    dcp_metadata.install_dcp_metadata_allowlist_patch()
    dcp_metadata.install_dcp_metadata_allowlist_patch()  # must not install twice

    safe_globals = importlib.import_module(fake_safe_globals)

    assert _loads_this_pythons_path(safe_globals)
    assert sum(
        isinstance(f, dcp_metadata._PatchAfterImportFinder) for f in sys.meta_path
    ) == (0 if imported_first else 1)
