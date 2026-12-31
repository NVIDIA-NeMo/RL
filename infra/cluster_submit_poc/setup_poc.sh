#!/usr/bin/env bash
set -euo pipefail

# One-command editable setup for patched SkyPilot & dstack POC environments.
# Usage:
#   ./infra/cluster_submit_poc/setup_poc.sh [all|skypilot|dstack] [INSTALL_ROOT]

TARGET="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT="${2:-${HOME}/.cache/nemo_rl_cluster_submit_poc}"

SKYPILOT_REPO="https://github.com/skypilot-org/skypilot.git"
SKYPILOT_COMMIT="4602d57baf95896d2cd742978f9ab9c2334afe3e"
SKYPILOT_PATCH="${SCRIPT_DIR}/patches/skypilot-v0.15.0.patch"

DSTACK_REPO="https://github.com/dstackai/dstack.git"
DSTACK_COMMIT="8ec035b9a776e38ef55dc6f94c9a85c43b7671dc"
DSTACK_PATCH="${SCRIPT_DIR}/patches/dstack-8ec035b.patch"

mkdir -p "${INSTALL_ROOT}"

clone_and_patch() {
  local name="$1" repo="$2" commit="$3" patch="$4" dest="$5"
  if [ -d "${dest}/.git" ]; then
    echo "[${name}] Reusing existing checkout at ${dest} (resetting to ${commit})"
    git -C "${dest}" fetch --depth 1 origin "${commit}" >/dev/null 2>&1 || true
    git -C "${dest}" checkout -f "${commit}"
    git -C "${dest}" reset --hard "${commit}"
  else
    echo "[${name}] Shallow-cloning ${repo} @ ${commit} -> ${dest}"
    mkdir -p "${dest}"
    git -C "${dest}" init -q
    git -C "${dest}" remote add origin "${repo}"
    git -C "${dest}" fetch --depth 1 origin "${commit}"
    git -C "${dest}" checkout -q FETCH_HEAD
  fi
  echo "[${name}] Applying patch $(basename "${patch}")"
  git -C "${dest}" apply --check "${patch}"
  git -C "${dest}" apply "${patch}"
}

setup_skypilot() {
  local src="${INSTALL_ROOT}/skypilot_src"
  local venv="${INSTALL_ROOT}/venvs/skypilot"
  clone_and_patch "skypilot" "${SKYPILOT_REPO}" "${SKYPILOT_COMMIT}" "${SKYPILOT_PATCH}" "${src}"
  echo "[skypilot] Creating Python 3.12 editable venv at ${venv}"
  uv venv --python 3.12 "${venv}" --clear
  uv pip install --python "${venv}/bin/python" -e "${src}[kubernetes,slurm]"
  echo "[skypilot] Ready: ${venv}/bin/sky"
}

setup_dstack() {
  local src="${INSTALL_ROOT}/dstack_src"
  local venv="${INSTALL_ROOT}/venvs/dstack"
  clone_and_patch "dstack" "${DSTACK_REPO}" "${DSTACK_COMMIT}" "${DSTACK_PATCH}" "${src}"
  echo "[dstack] Creating Python 3.12 editable venv at ${venv}"
  uv venv --python 3.12 "${venv}" --clear
  uv pip install --python "${venv}/bin/python" -e "${src}[all]"
  echo "[dstack] Ready: ${venv}/bin/dstack"
}

case "${TARGET}" in
  all)
    setup_skypilot
    setup_dstack
    ;;
  skypilot)
    setup_skypilot
    ;;
  dstack)
    setup_dstack
    ;;
  *)
    echo "Usage: $0 [all|skypilot|dstack] [INSTALL_ROOT]" >&2
    exit 1
    ;;
esac

echo ""
echo "Setup complete! Binaries:"
[ -x "${INSTALL_ROOT}/venvs/skypilot/bin/sky" ] && echo "  sky:    ${INSTALL_ROOT}/venvs/skypilot/bin/sky"
[ -x "${INSTALL_ROOT}/venvs/dstack/bin/dstack" ] && echo "  dstack: ${INSTALL_ROOT}/venvs/dstack/bin/dstack"
