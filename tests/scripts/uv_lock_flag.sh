#!/bin/bash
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
