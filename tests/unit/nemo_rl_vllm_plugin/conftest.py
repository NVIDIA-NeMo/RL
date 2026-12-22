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

import importlib.util
import sys
import types

import pytest


@pytest.fixture
def require_vllm():
    """Skip the test unless the installed vLLM is in a range, e.g. ``">=0.33,<0.34"``.

    For a test of code a change runs on one vLLM range only.
    """
    from nemo_rl_vllm_plugin.versions import installed_vllm
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    def require(spec: str) -> None:
        installed = installed_vllm()
        if not SpecifierSet(spec).contains(Version(installed), prereleases=True):
            pytest.skip(f"tests code for vLLM {spec}; vLLM {installed} is installed")

    return require


@pytest.fixture
def vllm_module_copy(monkeypatch):
    """Import a fresh copy of an installed vLLM module under a private name.

    The copy runs the installed file again, so none of the plugin's in-memory fixes
    are in it, whatever ran earlier in this process. A test applies the fix it checks
    with ``rewrite()``, which reads the same file. The private name sits in the
    module's own package, so relative imports in the file still work.
    """

    def import_copy(module_name: str) -> types.ModuleType:
        package, _, leaf = module_name.rpartition(".")
        name = f"{package}._nrl_test_{leaf}"
        origin = importlib.util.find_spec(module_name).origin
        spec = importlib.util.spec_from_file_location(name, origin)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return import_copy
