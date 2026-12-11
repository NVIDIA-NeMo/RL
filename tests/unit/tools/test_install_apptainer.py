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


import os
import subprocess
from pathlib import Path

import pytest

INSTALLER = Path(__file__).parents[3] / "docker/install_apptainer.sh"


def run_download(
    tmp_path: Path, command: str, *, token: str = "", local: str = ""
) -> subprocess.CompletedProcess[str]:
    # Load the production functions without running apt or installing binaries.
    source = INSTALLER.read_text().split("install_go() {", 1)[0]
    source = source.replace('DEB_ARCH="$(dpkg --print-architecture)"', "DEB_ARCH=amd64")
    return subprocess.run(
        ["bash", "-x", "-c", source + command],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GITHUB_TOKEN": token,
            "APPTAINER_DOWNLOAD_DIR": local,
        },
        text=True,
        capture_output=True,
        check=False,
    )


def fake_curl(tmp_path: Path) -> Path:
    record = tmp_path / "requests"
    curl = tmp_path / "curl"
    curl.write_text("""#!/bin/bash
set -eu
printf '%s\\n' "$*" >> requests
printf '%s\\n' "$@" >> curl-argv
if [[ "$*" == *'--config -'* ]]; then cat >> requests; fi
if [[ "$*" == *'/releases/tags/'* ]]; then
    printf '{"assets":[{"id":123,"name":"apptainer-1.4.5.tar.gz"}]}'
else
    printf downloaded
fi
""")
    curl.chmod(0o755)
    return record


@pytest.mark.parametrize(
    "token", ["test_token", "header.payload.signature-_", "azAZ09-._~+/=="]
)
@pytest.mark.parametrize(
    "url, endpoint",
    [
        (
            "https://github.com/apptainer/apptainer/releases/download/v1.4.5/apptainer-1.4.5.tar.gz",
            "/releases/assets/123",
        ),
        (
            "https://github.com/tytso/e2fsprogs/pull/246.patch",
            "/repos/tytso/e2fsprogs/pulls/246",
        ),
    ],
)
def test_authenticated_download_hides_token(
    tmp_path: Path, url: str, endpoint: str, token: str
) -> None:
    record = fake_curl(tmp_path)
    result = run_download(
        tmp_path, f'download_apptainer_file "{url}" output', token=token
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output").read_text() == "downloaded"
    requests = record.read_text()
    assert endpoint in requests
    assert f'header = "Authorization: Bearer {token}"\n' in requests
    assert token not in (tmp_path / "curl-argv").read_text()
    assert token not in result.stdout + result.stderr
    assert "--location-trusted" not in requests
    if url.endswith(".patch"):
        assert "application/vnd.github.diff" in requests


def test_local_download_fails_closed(tmp_path: Path) -> None:
    record = fake_curl(tmp_path)
    local = tmp_path / "prefetched"
    local.mkdir()
    (local / "source.tar.gz").write_bytes(b"source bytes")
    result = run_download(
        tmp_path,
        "download_apptainer_file https://unused source.tar.gz",
        local=str(local),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "source.tar.gz").read_bytes() == b"source bytes"
    result = run_download(
        tmp_path,
        "download_apptainer_file https://unused missing.patch",
        local=str(local),
    )
    assert result.returncode != 0
    assert not record.exists()


def test_prefetched_custom_setup_context(tmp_path: Path) -> None:
    record = fake_curl(tmp_path)
    context = tmp_path / "custom-setup"
    context.mkdir()
    (context / "install_apptainer.sh").write_bytes(INSTALLER.read_bytes())
    release = "apptainer-1.4.5.tar.gz"
    (context / release).write_bytes(b"release bytes")
    result = run_download(
        tmp_path,
        f"download_apptainer_file https://github.com/apptainer/apptainer/releases/download/v1.4.5/{release} {release}",
        local=str(context),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / release).read_bytes() == b"release bytes"
    assert not record.exists()


def test_dependency_failure_stops_downloads(tmp_path: Path) -> None:
    spec = tmp_path / "dist/rpm/apptainer.spec.in"
    spec.parent.mkdir(parents=True)
    spec.write_text(
        "%global helper_version 1.0\n# URL: https://github.com/owner/repo/pull/1.patch\nPatch1: first.patch\nSource2: https://github.com/owner/repo/archive/v%{helper_version}/helper.tar.gz\n"
    )
    local = tmp_path / "prefetched"
    local.mkdir()
    (local / "helper.tar.gz").write_bytes(b"helper bytes")
    result = run_download(
        tmp_path,
        "if download_apptainer_dependencies; then exit 0; else exit $?; fi",
        local=str(local),
    )
    assert result.returncode != 0
    assert not (tmp_path / "helper.tar.gz").exists()


def test_dependency_substitutions_and_local_names(tmp_path: Path) -> None:
    spec = tmp_path / "dist/rpm/apptainer.spec.in"
    spec.parent.mkdir(parents=True)
    spec.write_text(
        "%global helper_version 1.0\nSource1: https://github.com/owner/repo/archive/v%{helper_version}/helper-%{helper_version}.tar.gz\n# URL: https://github.com/owner/repo/pull/1.patch\nPatch2: helper.patch\n"
    )
    local = tmp_path / "prefetched"
    local.mkdir()
    for name in ("helper-1.0.tar.gz", "helper.patch"):
        (local / name).write_text(name)
    result = run_download(tmp_path, "download_apptainer_dependencies", local=str(local))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "helper-1.0.tar.gz").read_text() == "helper-1.0.tar.gz"
    assert (tmp_path / "helper.patch").read_text() == "helper.patch"


@pytest.mark.parametrize(
    "token,url",
    [
        ("test_token", "https://example.com/source.tar.gz"),
        *[
            (
                f"bad{character}token",
                "https://github.com/tytso/e2fsprogs/pull/246.patch",
            )
            for character in ['"', "'", "\\", " ", *map(chr, range(1, 32)), chr(127)]
        ],
        ("bad=token", "https://github.com/tytso/e2fsprogs/pull/246.patch"),
    ],
)
def test_rejects_unsafe_authenticated_request(
    tmp_path: Path, token: str, url: str
) -> None:
    record = fake_curl(tmp_path)
    result = run_download(
        tmp_path, f'download_apptainer_file "{url}" output', token=token
    )
    assert result.returncode != 0
    assert token not in result.stdout + result.stderr
    assert not record.exists()
