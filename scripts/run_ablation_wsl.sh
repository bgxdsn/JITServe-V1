#!/usr/bin/env bash
# Ablation experiments: priority-only (no sliding window) and no candidate filter.
set -euo pipefail

ROOT=/home/jhb/vllm-opt
VENV=$ROOT/.venv
SCRIPTS=$ROOT/scripts
RESULTS=$ROOT/bench-results/jitserve/ablation
PY=$VENV/bin/python
SEED=${SEED:-1}

mkdir -p "$RESULTS"

run_variant() {
  local name=$1 no_filter=$2 no_window=$3

  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3

  echo "===== ablation: $name (no_filter=$no_filter no_window=$no_window) ====="
  JITSERVE_ENABLED=1 JITSERVE_CUTOFF=0.8 \
  JITSERVE_NO_FILTER="$no_filter" JITSERVE_NO_WINDOW="$no_window" \
    "$VENV/bin/vllm" serve /home/jhb/huggingface/Qwen3-0.6B \
      --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 8000 \
      --dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 \
      --max-num-seqs 4 --enforce-eager --enable-per-request-metrics \
      > "$RESULTS/${name}_server.log" 2>&1 &

  if ! bash "$SCRIPTS/wait_server.sh" 200; then
    echo "server failed"; tail -30 "$RESULTS/${name}_server.log"; return 1
  fi

  cd "$RESULTS"
  "$PY" "$SCRIPTS/slo_bench_client.py" \
    --rate 2.0 --count 40 --deadline-slack 4.0 \
    --concurrency 16 --seed "$SEED" \
    --output "${name}_s${SEED}.jsonl" > "${name}_s${SEED}_summary.json"
  "$PY" "$SCRIPTS/compute_metrics.py" "${name}_s${SEED}.jsonl" \
    --output "${name}_s${SEED}_metrics.json" > /dev/null
  echo "===== $name done ====="
}

run_variant priority_only 0 1
run_variant gmax_no_filter 1 0

pkill -f 'vllm serve' 2>/dev/null || true
pkill -f 'VLLM::EngineCore' 2>/dev/null || true
echo "===== ablation complete ====="
ls -la "$RESULTS"
