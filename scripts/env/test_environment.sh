#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ -z "${CONDA_PREFIX:-}" ]] || [[ ! -x "$CONDA_PREFIX/bin/python" ]]; then
  echo "Activate the MatchRetro Conda environment first." >&2
  exit 2
fi

ARGS=(
  --repo-root "$REPO_ROOT"
  --expect-prefix "$CONDA_PREFIX"
  --rdkit-profile "${MATCHRETRO_RDKIT_PROFILE:-modified}"
)
if [[ "${MATCHRETRO_ALLOW_CPU:-0}" != "1" ]]; then
  ARGS+=(--require-cuda)
fi

env -u RDBASE -u PYTHONPATH -u LD_LIBRARY_PATH \
  "$CONDA_PREFIX/bin/python" "$SCRIPT_DIR/test_environment.py" "${ARGS[@]}"
