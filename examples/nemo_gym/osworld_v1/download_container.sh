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

set -euo pipefail

if [[ $# != 2 || -z "${1:-}" || "${2:-}" != *.sqsh ]]; then
  echo "Usage: $0 NEMO_RL_ENROOT_URI OUTPUT.sqsh (see DEPLOYMENT.md)" >&2
  exit 2
fi

# Preserve trailing newlines in both the supplied parent and any symlink target.
IFS= read -r -d '' output_dir < <(dirname -z -- "$2") || exit 2
if [[ "$2" == *[[:space:]]* ]]; then
  echo "Pyxis container paths cannot contain whitespace: $2" >&2
  exit 2
fi
mkdir -p -- "$output_dir"
IFS= read -r -d '' parent < <(readlink -ez -- "$output_dir") || exit 2
destination="$parent/${2##*/}"
if [[ "$destination" == *[,:[:space:]]* ]]; then
  echo "Pyxis container paths cannot contain commas, colons, or whitespace: $destination" >&2
  exit 2
fi
if [[ -e "$destination" || -L "$destination" ]]; then
  echo "Refusing to overwrite an existing image: $destination" >&2
  exit 2
fi

# A failed or concurrent import must never replace the image used by a queued job.
staging="$(mktemp -d -- "$destination.partial.XXXXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
enroot import -o "$staging/image.sqsh" -- "$1" >&2
if [[ ! -s "$staging/image.sqsh" ]]; then
  echo "Enroot did not produce a nonempty image" >&2
  exit 2
fi
digest="$(sha256sum < "$staging/image.sqsh" | awk '{print $1}')"
ln -T -- "$staging/image.sqsh" "$destination"
printf 'CONTAINER=%q\nOSWORLD_CONTAINER_SHA256=%s\n' "$destination" "$digest"
