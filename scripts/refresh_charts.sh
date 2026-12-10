#!/usr/bin/env bash
set -euo pipefail
BASE=/home/jhb/vllm-opt/bench-results/jitserve
/home/jhb/vllm-opt/.venv/bin/python /home/jhb/vllm-opt/scripts/generate_charts.py \
  "$BASE/repeats" --output "$BASE/repeats/charts"
ls -la "$BASE/repeats/charts"
