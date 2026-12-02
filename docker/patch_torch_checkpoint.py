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

"""Apply the bounded torch-dist writer fix to prebuilt container environments."""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import tempfile

# PyTorch v2.13.0/v2.14.0, torch/distributed/checkpoint/filesystem.py.
# Keep TORCH_SAVE tensors transient; only safetensors needs a whole-file dictionary.
SOURCE_HASHES = {
    "2.13.0": (
        "babf16837ad51d553fa1312c86f95341be0345d639c12c220bda02d32b9e8a63",
        "3a260953696b73f8032a3cbdce5faa2b29d37931ca2370d6b625ec0965554178",
    ),
    "2.14.0": (
        "951f55c19c01c52f219d2cc12c48ebe38be62ecaf0b57b066722eaededbc96d6",
        "7133464a054059cd2065567f0d2b492466ea3f65ff8a42aad67ebf7b63aabe50",
    ),
}
# SGLang's separate inference environment does not use the checkpoint backend.
INFERENCE_ONLY_VERSIONS = {"2.11.0"}
PATCH = Path(__file__).with_name("torch_checkpoint_retention.patch")
WRITER_PATH = "torch/distributed/checkpoint/filesystem.py"


def patched_source(source: bytes, *, version: str) -> bytes:
    """Validate and patch an inspected upstream filesystem implementation."""
    version = version.split("+", 1)[0]
    if version not in SOURCE_HASHES:
        raise ValueError(f"Unsupported torch checkpoint version {version}")
    original_hash, fixed_hash = SOURCE_HASHES[version]
    digest = hashlib.sha256(source).hexdigest()
    if digest == fixed_hash:
        return source
    if digest != original_hash:
        raise ValueError(f"Unrecognized torch {version} checkpoint writer: {digest}")
    with tempfile.TemporaryDirectory(prefix="torch-checkpoint-patch-") as directory:
        target = Path(directory) / "filesystem.py"
        target.write_bytes(source)
        subprocess.run(
            ["git", "apply", "--no-index", str(PATCH.resolve())],
            cwd=directory,
            check=True,
        )
        result = target.read_bytes()
    if hashlib.sha256(result).hexdigest() != fixed_hash:
        raise ValueError(f"Unexpected patched torch {version} checkpoint writer")
    return result


def _installed_version(writer: Path) -> str:
    version_file = writer.parents[2] / "version.py"
    for node in ast.parse(version_file.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        ):
            version = ast.literal_eval(node.value)
            if isinstance(version, str):
                return version.split("+", 1)[0]
    raise ValueError(f"Missing torch version in {version_file}")


def patch_installations(roots: list[Path]) -> int:
    """Patch installed venvs and expanded uv wheels without modifying hardlinks."""
    writers: set[Path] = set()
    for root in roots:
        for pattern in (
            WRITER_PATH,
            f"lib/python*/site-packages/{WRITER_PATH}",
            f"*/lib/python*/site-packages/{WRITER_PATH}",
            f"archive-v0/*/{WRITER_PATH}",
        ):
            writers.update(path.resolve() for path in root.glob(pattern))
    if not writers:
        raise ValueError("No installed torch checkpoint writers found")

    replacements: list[tuple[Path, bytes]] = []
    for writer in sorted(writers):
        version = _installed_version(writer)
        if version in INFERENCE_ONLY_VERSIONS:
            continue
        if version not in SOURCE_HASHES:
            raise ValueError(
                f"Unsupported torch checkpoint version {version}: {writer}"
            )
        source = writer.read_bytes()
        result = patched_source(source, version=version)
        if result != source:
            replacements.append((writer, result))

    for writer, result in replacements:
        original_stat = writer.stat()
        with tempfile.NamedTemporaryFile(
            dir=writer.parent, prefix=".filesystem.", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            try:
                temporary.write(result)
                temporary.flush()
                os.fsync(temporary.fileno())
                os.fchmod(temporary.fileno(), stat.S_IMODE(original_stat.st_mode))
                if os.geteuid() == 0:
                    os.fchown(
                        temporary.fileno(), original_stat.st_uid, original_stat.st_gid
                    )
                os.replace(temporary_path, writer)
            finally:
                temporary_path.unlink(missing_ok=True)
        for bytecode in (writer.parent / "__pycache__").glob("filesystem.*.pyc"):
            bytecode.unlink()
    return len(replacements)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    count = patch_installations(args.roots)
    print(f"Patched {count} torch checkpoint writer(s)")


if __name__ == "__main__":
    main()
