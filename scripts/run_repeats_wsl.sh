#!/usr/bin/env bash
# Repeat one policy across multiple seeds on a single server instance.
# Usage: bash run_repeats_wsl.sh {fcfs|gmax}
set -euo pipefail

ROOT=/home/jhb/vllm-opt
VENV=$ROOT/.venv
SCRIPTS=$ROOT/scripts
RESULTS=$ROOT/bench-results/jitserve
PY=$VENV/bin/python
POLICY=${1:?usage: run_repeats_wsl.sh fcfs|gmax}

if [ "$POLICY" = gmax ]; then ENABLED=1; else ENABLED=0; fi

mkdir -p "$RESULTS/repeats"
pkill -f 'vllm serve' 2>/dev/null || true
pkill -f 'VLLM::EngineCore' 2>/dev/null || true
sleep 3

JITSERVE_ENABLED="$ENABLED" JITSERVE_CUTOFF=0.8 \
  "$VENV/bin/vllm" serve /home/jhb/huggingface/Qwen3-0.6B \
    --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 8000 \
    --dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 \
    --max-num-seqs 4 --enforce-eager --enable-per-request-metrics \
    > "$RESULTS/repeats/${POLICY}_server.log" 2>&1 &

if ! bash "$SCRIPTS/wait_server.sh" 200; then
  echo "server failed"; tail -30 "$RESULTS/repeats/${POLICY}_server.log"; exit 1
fi

for seed in 2 3 4; do
  echo "===== $POLICY seed=$seed ====="
  cd "$RESULTS/repeats"
  "$PY" "$SCRIPTS/slo_bench_client.py" \
    --rate 2.0 --count 40 --deadline-slack 4.0 \
    --concurrency 16 --seed "$seed" \
    --output "${POLICY}_s${seed}.jsonl" > "${POLICY}_s${seed}_summary.json"
  "$PY" "$SCRIPTS/compute_metrics.py" "${POLICY}_s${seed}.jsonl" \
    --output "${POLICY}_s${seed}_metrics.json" > /dev/null
done

pkill -f 'vllm serve' 2>/dev/null || true
pkill -f 'VLLM::EngineCore' 2>/dev/null || true
echo "===== $POLICY repeats done ====="
ls -la "$RESULTS/repeats"
