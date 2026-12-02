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

"""Exercise the build-time writer patch against installed PyTorch source."""

from __future__ import annotations

import __future__
import ast
from collections.abc import Callable
import gc
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "docker/patch_torch_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("patch_torch_checkpoint", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PATCHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PATCHER)


@pytest.fixture
def upstream_source() -> tuple[str, bytes, bytes]:
    # These behavioral tests need the optional checkpoint runtime, not CUDA.
    torch = pytest.importorskip("torch")
    from torch.distributed.checkpoint import filesystem

    version = torch.__version__.split("+", 1)[0]
    if version not in PATCHER.SOURCE_HASHES:
        pytest.skip(f"Writer patch targets torch 2.13/2.14, installed {version}")
    assert filesystem.__file__ is not None
    source = Path(filesystem.__file__).read_bytes()
    fixed = PATCHER.patched_source(source, version=version)
    # Reverse only in an isolated directory to reproduce the upstream control.
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "filesystem.py"
        target.write_bytes(fixed)
        subprocess.run(
            ["git", "apply", "--no-index", "--reverse", str(PATCHER.PATCH)],
            cwd=directory,
            check=True,
        )
        original = target.read_bytes()
    return version, original, fixed


def _installation(root: Path, source: bytes, *, version: str) -> Path:
    package = root / "lib/python3.13/site-packages/torch"
    writer = package / "distributed/checkpoint/filesystem.py"
    writer.parent.mkdir(parents=True)
    writer.write_bytes(source)
    (package / "version.py").write_text(f"__version__ = {version!r}\n")
    return writer


def test_atomic_patch_preserves_other_hardlinks_and_is_idempotent(
    tmp_path: Path, upstream_source: tuple[str, bytes, bytes]
) -> None:
    version, original, fixed = upstream_source
    writer = _installation(tmp_path / "venv", original, version=version)
    writer.chmod(0o640)
    cache_link = tmp_path / "unselected-cache-copy"
    os.link(writer, cache_link)
    assert PATCHER.patch_installations([tmp_path / "venv"]) == 1
    assert writer.read_bytes() == fixed
    assert cache_link.read_bytes() == original
    assert writer.stat().st_mode & 0o777 == 0o640
    inode = writer.stat().st_ino
    assert PATCHER.patch_installations([tmp_path / "venv"]) == 0
    assert writer.stat().st_ino == inode


def test_unknown_source_fails_before_patching_any_environment(
    tmp_path: Path, upstream_source: tuple[str, bytes, bytes]
) -> None:
    version, original, _ = upstream_source
    first = _installation(tmp_path / "a", original, version=version)
    second = _installation(tmp_path / "b", original + b"\n# changed\n", version=version)
    with pytest.raises(ValueError, match="Unrecognized"):
        PATCHER.patch_installations([tmp_path])
    assert first.read_bytes() == original
    assert second.read_bytes().endswith(b"# changed\n")


def test_unknown_torch_version_is_rejected(tmp_path: Path) -> None:
    writer = _installation(tmp_path / "venv", b"# untouched\n", version="99.0.0")
    with pytest.raises(ValueError, match="Unsupported torch checkpoint version"):
        PATCHER.patch_installations([tmp_path / "venv"])
    assert writer.read_bytes() == b"# untouched\n"


def test_empty_root_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No installed torch"):
        PATCHER.patch_installations([tmp_path])


def test_scans_main_workers_and_expanded_wheel_cache(
    tmp_path: Path, upstream_source: tuple[str, bytes, bytes]
) -> None:
    version, original, fixed = upstream_source
    main = _installation(tmp_path / "main", original, version=version)
    worker = _installation(tmp_path / "workers/policy", original, version=version)
    cached = (
        tmp_path / "cache/archive-v0/wheel/torch/distributed/checkpoint/filesystem.py"
    )
    cached.parent.mkdir(parents=True)
    cached.write_bytes(original)
    (cached.parents[2] / "version.py").write_text(f"__version__ = {version!r}\n")
    assert (
        PATCHER.patch_installations(
            [tmp_path / "main", tmp_path / "workers", tmp_path / "cache"]
        )
        == 3
    )
    assert all(path.read_bytes() == fixed for path in (main, worker, cached))


def _writer_function(
    source: bytes, filesystem: types.ModuleType
) -> Callable[..., None]:
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_write_files_from_queue"
    )
    namespace = dict(vars(filesystem))
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            "<checkpoint-writer>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace["_write_files_from_queue"]


def test_torch_save_releases_resolved_tensors_and_roundtrips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream_source: tuple[str, bytes, bytes],
) -> None:
    # Import only when the optional runtime fixture is available.
    import torch
    import torch.distributed.checkpoint as checkpoint
    from torch.distributed.checkpoint import DefaultSavePlanner, filesystem
    from torch.distributed.checkpoint.planner import WriteItem
    from torch.multiprocessing.reductions import StorageWeakRef

    _, original, fixed = upstream_source
    state = {f"tensor_{index}": torch.arange(32) + index for index in range(16)}
    peaks = []

    class FreshTensorPlanner(DefaultSavePlanner):
        def __init__(self) -> None:
            super().__init__()
            self.live: list[StorageWeakRef] = []
            self.peak = 0

        def resolve_data(self, write_item: WriteItem) -> torch.Tensor | io.BytesIO:
            value = super().resolve_data(write_item)
            if isinstance(value, torch.Tensor):
                # Collect serializer cycles; a writer's retained dictionary stays live.
                gc.collect()
                value = value.clone()
                self.live.append(StorageWeakRef(value.untyped_storage()))
                self.peak = max(self.peak, sum(not ref.expired() for ref in self.live))
            return value

    for name, source in (("upstream", original), ("fixed", fixed)):
        monkeypatch.setattr(
            filesystem, "_write_files_from_queue", _writer_function(source, filesystem)
        )
        planner = FreshTensorPlanner()
        directory = tmp_path / name
        checkpoint.save(
            state,
            storage_writer=filesystem.FileSystemWriter(
                directory, per_thread_copy_ahead=0
            ),
            planner=planner,
        )
        restored = {key: torch.empty_like(value) for key, value in state.items()}
        checkpoint.load(restored, checkpoint_id=directory)
        assert all(torch.equal(restored[key], value) for key, value in state.items())
        peaks.append(planner.peak)
    assert peaks[0] == len(state)
    assert peaks[1] <= 2


def test_safetensors_preserves_values_and_offsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream_source: tuple[str, bytes, bytes],
) -> None:
    # Safetensors is an optional dependency of the checkpoint runtime.
    import torch
    import torch.distributed.checkpoint as checkpoint
    from safetensors import safe_open
    from torch.distributed.checkpoint import filesystem
    from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY

    _, original, fixed = upstream_source
    state = {f"tensor_{index}": torch.arange(16) + index for index in range(4)}
    metadata = []
    for name, source in (("upstream", original), ("fixed", fixed)):
        monkeypatch.setattr(
            filesystem, "_write_files_from_queue", _writer_function(source, filesystem)
        )
        directory = tmp_path / name
        checkpoint.save(
            state,
            storage_writer=filesystem.FileSystemWriter(
                directory,
                per_thread_copy_ahead=0,
                serialization_format=filesystem.SerializationFormat.SAFETENSORS,
            ),
        )
        with safe_open(str(next(directory.glob("*.distcp"))), framework="pt") as saved:
            assert set(saved.keys()) == set(state)
            assert all(
                torch.equal(saved.get_tensor(key), value)
                for key, value in state.items()
            )
            metadata.append(json.loads(saved.metadata()[CUSTOM_METADATA_KEY]))
    assert metadata[0] == metadata[1]
