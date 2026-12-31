#!/bin/bash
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

# The wheels omit the license. Install it from the matching source release
# for each version present in the venvs and uv cache.
set -euo pipefail

declare -A MOONCAKE_SOURCE_SHA256=(
    [0.3.11.post1]=13bf6529362b3587e150e6b25cc0085d52a6d8b300b2c1912f2b280fed2baa57
    [0.3.13.post1]=5c6ca3413c054cb3486e68775528ee7ffc305069c2656cf790c7637adee15308
    [0.3.14]=28dd92364faae0ffe15aebf70301c3d00d8b3820222f8c8dfc4ec67b78cd5baf
)

if (($# == 0)); then
    echo "Usage: $0 <dir> [<dir> ...]" >&2
    exit 2
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

preserve_mooncake_license() {
    local version="$1"
    local src_dir="${WORK_DIR}/src-${version}"
    local tarball="${WORK_DIR}/mooncake-${version}.tar.gz"
    local notice_dir="/usr/local/share/licenses/mooncake/${version}"
    local license_file
    local -a notices

    if [[ -z "${MOONCAKE_SOURCE_SHA256[${version}]:-}" ]]; then
        echo "Mooncake ${version}: no verified source checksum available" >&2
        return 1
    fi
    curl -fsSL --retry 3 -o "${tarball}" \
        "https://github.com/kvcache-ai/Mooncake/archive/refs/tags/v${version}.tar.gz"
    echo "${MOONCAKE_SOURCE_SHA256[${version}]}  ${tarball}" | sha256sum -c - >&2
    mkdir "${src_dir}"
    tar -C "${src_dir}" --strip-components=1 -xzf "${tarball}"

    license_file="$(find "${src_dir}" -maxdepth 1 -type f \( -iname 'license*' -o -iname 'copying*' \) -print -quit)"
    if [[ -z "${license_file}" ]]; then
        echo "No Mooncake license file found for ${version}" >&2
        return 1
    fi
    mapfile -d '' -t notices < <(find "${src_dir}" -maxdepth 1 -type f \
        \( -iname 'license*' -o -iname 'notice*' -o -iname 'copying*' -o -iname 'copyright*' \) -print0)
    install -d "${notice_dir}"
    install -m 644 "${notices[@]}" "${notice_dir}/"
}

# Both architectures have wheel metadata, even when there is no Go library.
find "$@" -xdev -type d -name 'mooncake_transfer_engine*.dist-info' -printf '%f\0' > "${WORK_DIR}/wheels"
declare -A notices_written
while IFS= read -r -d '' dist_info; do
    version="${dist_info#mooncake_transfer_engine*-}"
    version="${version%.dist-info}"
    if [[ -z "${notices_written[${version}]:-}" ]]; then
        preserve_mooncake_license "${version}"
        notices_written["${version}"]=1
    fi
done < "${WORK_DIR}/wheels"
