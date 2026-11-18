#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${FLOW_LABELING_CORE_PYTHON:-$HOME/.cache/flow_labeling/envs/core/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  printf '%s\n' 'Create core first: uv venv --python 3.11 ~/.cache/flow_labeling/envs/core'
  printf 'Then install: uv pip install --python %q -e .\n' "$PYTHON"
  exit 2
fi
exec "$PYTHON" "$ROOT/scripts/bootstrap.py" "$@"
