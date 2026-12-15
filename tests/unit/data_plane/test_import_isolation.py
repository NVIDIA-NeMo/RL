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
"""Keep TQ interfaces and capture imports independent of unrelated backends."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

G_REPO_ROOT = Path(__file__).resolve().parents[3]
G_BACKENDS = ("megatron", "nemo_automodel", "vllm", "sglang", "tensorrt_llm")
G_COMMON_MODULES = (
    "nemo_rl.data_plane",
    "nemo_rl.data_plane.interfaces",
    "nemo_rl.data_plane.factory",
    "nemo_rl.data_plane.adapters.transfer_queue",
    "nemo_rl.data_plane.codec",
    "nemo_rl.data_plane.column_io",
    "nemo_rl.data_plane.tq_token_sink",
    "nemo_rl.data_plane.prefix_writer_actor",
    "nemo_rl.models.generation.capture_context",
)
G_IMPORT_PROBE = """
import faulthandler
import importlib
import importlib.abc
import importlib.util
import json
import sys
import time

target, forbidden = json.loads(sys.argv[1])
available = {name: importlib.util.find_spec(name) is not None for name in forbidden}
attempts = []

class BlockBackends(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if fullname.split('.')[0] in forbidden:
            attempts.append(fullname)
            raise AssertionError(f'Unrelated backend import: {fullname}')

preloaded = sorted(name for name in sys.modules if name.split('.')[0] in forbidden)
assert not preloaded, f'Backend already loaded before the probe: {preloaded}'
sys.meta_path.insert(0, BlockBackends())
started = time.monotonic()
faulthandler.dump_traceback_later(60, repeat=True)
try:
    importlib.import_module(target)
finally:
    faulthandler.cancel_dump_traceback_later()
    loaded = sorted(name for name in sys.modules if name.split('.')[0] in forbidden)
    print('TQ_IMPORT_RESULT=' + json.dumps({
        'module': target,
        'interpreter': sys.executable,
        'available_backends': available,
        'blocked_backends': forbidden,
        'blocked_attempts': attempts,
        'forbidden_loaded': loaded,
        'imported_roots': sorted({name.split('.')[0] for name in sys.modules}),
        'seconds': time.monotonic() - started,
    }), flush=True)
assert not loaded, f'Unrelated backend modules loaded: {loaded}'
assert not attempts, f'Unrelated backend imports attempted: {attempts}'
"""


def _assert_import_isolated(
    module: str,
    forbidden: tuple[str, ...],
    record_property: Callable[[str, object], None],
) -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env["PYTHONPATH"] = str(G_REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", G_IMPORT_PROBE, json.dumps((module, forbidden))],
        cwd=G_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    reports = [
        line.removeprefix("TQ_IMPORT_RESULT=")
        for line in result.stdout.splitlines()
        if line.startswith("TQ_IMPORT_RESULT=")
    ]
    for report in reports:
        record_property("import_probe", report)
    assert result.returncode == 0, (
        f"{module} failed in {sys.executable}\n{result.stdout}\n{result.stderr}"
    )
    assert len(reports) == 1, f"Missing import report: {result.stdout}"
    report = json.loads(reports[0])
    assert report["module"] == module
    assert not report["forbidden_loaded"] and not report["blocked_attempts"]


@pytest.mark.parametrize("module", G_COMMON_MODULES)
def test_shared_tq_imports_no_backend(
    module: str, record_property: Callable[[str, object], None]
) -> None:
    """Shared interfaces, clients and sinks load with all backend imports blocked."""
    _assert_import_isolated(module, G_BACKENDS, record_property)


@pytest.mark.mcore
@pytest.mark.parametrize(
    "module",
    ("nemo_rl.data_plane.worker_mixin", "nemo_rl.models.policy.tq_policy"),
)
def test_policy_tq_imports_no_inference_backend(
    module: str, record_property: Callable[[str, object], None]
) -> None:
    """The training-side TQ path loads without an inference framework."""
    _assert_import_isolated(module, ("vllm", "sglang", "tensorrt_llm"), record_property)


@pytest.mark.vllm
@pytest.mark.parametrize(
    "module",
    (
        "nemo_rl.models.generation.vllm.prompt_and_capture",
        "nemo_rl.models.generation.vllm.vllm_worker_async",
    ),
)
def test_generation_capture_imports_no_training_backend(
    module: str, record_property: Callable[[str, object], None]
) -> None:
    """Real vLLM capture entrypoints load without Megatron or Automodel."""
    _assert_import_isolated(module, ("megatron", "nemo_automodel"), record_property)
