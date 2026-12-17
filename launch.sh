#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY="${RSI_PYTHON:-python}"
out="${1:-results}"
test ! -e "$out"
for method in rl fixed frozen supervised; do
  "$PY" -u run.py --method "$method" --out "$out"
done
"$PY" audit.py "$out"
