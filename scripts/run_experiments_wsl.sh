#!/usr/bin/env bash
# FCFS vs GMAX experiment runner. Run INSIDE WSL via:
#   bash /home/jhb/vllm-opt/scripts/run_experiments_wsl.sh all
# All absolute paths live inside this file so the Windows shell cannot rewrite them.
set -euo pipefail

VENV=/home/jhb/vllm-opt/.venv
MODEL=/home/jhb/huggingface/Qwen3-0.6B
ROOT=/home/jhb/vllm-opt
RESULTS=$ROOT/bench-results/jitserve
SCRIPTS=$ROOT/scripts
PY=$VENV/bin/python

RATE=${RATE:-2.0}
COUNT=${COUNT:-40}
SLACK=${SLACK:-4.0}
CONCURRENCY=${CONCURRENCY:-16}
SEED=${SEED:-1}
WAIT_SEC=${WAIT_SEC:-200}

mkdir -p "$RESULTS"

stop_server() {
  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
}

start_server() {
  local name=$1 enabled=$2 cutoff=$3
  echo "===== starting server: $name (enabled=$enabled cutoff=$cutoff) ====="
  JITSERVE_ENABLED="$enabled" JITSERVE_CUTOFF="$cutoff" \
    "$VENV/bin/vllm" serve "$MODEL" \
      --served-model-name Qwen3-0.6B \
      --host 127.0.0.1 --port 8000 \
      --dtype half --max-model-len 2048 \
      --gpu-memory-utilization 0.75 --max-num-seqs 4 \
      --enforce-eager --enable-per-request-metrics \
      > "$RESULTS/${name}_server.log" 2>&1 &
  if ! bash "$SCRIPTS/wait_server.sh" "$WAIT_SEC"; then
    echo "server $name failed to become ready; tail of log:"
    tail -30 "$RESULTS/${name}_server.log"
    return 1
  fi
  echo "server $name READY"
}

run_policy() {
  local name=$1 enabled=$2 cutoff=$3
  stop_server
  start_server "$name" "$enabled" "$cutoff"

  echo "===== benchmark $name rate=$RATE count=$COUNT ====="
  cd "$RESULTS"
  "$PY" "$SCRIPTS/slo_bench_client.py" \
    --rate "$RATE" --count "$COUNT" --deadline-slack "$SLACK" \
    --concurrency "$CONCURRENCY" --seed "$SEED" \
    --output "${name}_r${RATE}.jsonl"
  "$PY" "$SCRIPTS/compute_metrics.py" "${name}_r${RATE}.jsonl" \
    --output "${name}_r${RATE}_metrics.json"
  echo "===== $name done ====="
}

MODE=${1:-fcfs}
case "$MODE" in
  fcfs) run_policy fcfs 0 0.8 ;;
  gmax) run_policy gmax 1 0.8 ;;
  all)
    run_policy fcfs 0 0.8
    run_policy gmax 1 0.8
    ;;
  *) echo "usage: $0 {fcfs|gmax|all}"; exit 1 ;;
esac

stop_server
echo "===== experiments complete ====="
ls -la "$RESULTS"
