#!/usr/bin/env bash
# Usage: bash scripts/train.sh E1   (or E1 E2 E3 E4 E5)
set -e
PY="${PYTHON:-/c/Users/zibiri/anaconda3/envs/layoutchunk/python.exe}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
for EXP in "$@"; do
  echo "=== Training $EXP ==="
  "$PY" experiments/train_baseline.py --exp "$EXP"
done
