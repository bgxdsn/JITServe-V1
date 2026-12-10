#!/usr/bin/env bash
# Re-run FCFS vs GMAX with the fixed v2 trace-driven benchmark.
set -euo pipefail

ROOT=/home/jhb/vllm-opt
VENV=$ROOT/.venv
SCRIPTS=$ROOT/scripts
RESULTS=$ROOT/bench-results/jitserve/v2
PY=$VENV/bin/python
TRACE=$RESULTS/trace_r2_s1.jsonl
RATE=${RATE:-2.0}
COUNT=${COUNT:-40}
SEED=${SEED:-1}
SLACK=${SLACK:-4.0}
EXPECT_VLLM_SHA=${EXPECT_VLLM_SHA:-}

mkdir -p "$RESULTS"

# Fail fast if the source tree is not the expected fork commit.
if [ -n "$EXPECT_VLLM_SHA" ]; then
  "$PY" "$SCRIPTS/collect_env_meta.py" --expect-vllm-sha "$EXPECT_VLLM_SHA" \
    > "$RESULTS/env_meta.json"
else
  "$PY" "$SCRIPTS/collect_env_meta.py" > "$RESULTS/env_meta.json"
fi
cat "$RESULTS/env_meta.json"

stop_server() {
  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
}

start_server() {
  local name=$1 enabled=$2
  echo "===== starting $name ====="
  JITSERVE_ENABLED="$enabled" JITSERVE_CUTOFF=0.8 \
    "$VENV/bin/vllm" serve /home/jhb/huggingface/Qwen3-0.6B \
      --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 8000 \
      --dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 \
      --max-num-seqs 4 --enforce-eager --enable-per-request-metrics \
      > "$RESULTS/${name}_server.log" 2>&1 &
  if ! bash "$SCRIPTS/wait_server.sh" 200; then
    echo "server failed"; tail -30 "$RESULTS/${name}_server.log"; exit 1
  fi
}

# 1. Generate the single shared trace.
echo "===== generating trace ====="
"$PY" "$SCRIPTS/generate_slo_trace.py" --rate "$RATE" --count "$COUNT" \
  --seed "$SEED" --deadline-slack "$SLACK" --output "$TRACE"

# 2. FCFS
stop_server
start_server fcfs 0
cd "$RESULTS"
"$PY" "$SCRIPTS/slo_bench_client_v2.py" --trace "$TRACE" \
  --output fcfs_v2.jsonl > fcfs_v2_summary.json
cat fcfs_v2_summary.json

# 3. GMAX
stop_server
start_server gmax 1
cd "$RESULTS"
"$PY" "$SCRIPTS/slo_bench_client_v2.py" --trace "$TRACE" \
  --output gmax_v2.jsonl > gmax_v2_summary.json
cat gmax_v2_summary.json

stop_server
echo "===== v2 re-run complete ====="
ls -la "$RESULTS"
