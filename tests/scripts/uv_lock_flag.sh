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

# Shell twin of uv_lock_flag() in nemo_rl/utils/venvs.py: prints --frozen when
# UV_FROZEN is 1/true/yes/on (any case, spaces ignored), else --locked.
# `--locked` on the command line overrides UV_FROZEN, so scripts that must
# honor UV_FROZEN pass this flag instead of a literal `--locked`.
# tests/unit/utils/test_venvs.py checks that the two agree.
uv_lock_flag() {
  local value
  # tr rather than ${value,,}, which bash 3.2 (macOS) lacks.
  value=$(printf '%s' "${UV_FROZEN:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')
  case "$value" in 1|true|yes|on) echo --frozen ;; *) echo --locked ;; esac
}
