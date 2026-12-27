#!/usr/bin/env bash
# Usage: bash scripts/evaluate.sh
set -e
PY="${PYTHON:-/c/Users/zibiri/anaconda3/envs/layoutchunk/python.exe}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
"$PY" experiments/ablation.py
"$PY" experiments/robustness.py
"$PY" visualization/plot_loss.py
"$PY" visualization/plot_metrics.py
