#!/usr/bin/env bash
# Paired FCFS vs GMAX runs across multiple seeds with strict environment checks.
#
# For every seed:
#   - generate one fixed trace                                (generate_slo_trace.py)
#   - start a FCFS server, run the trace, stop it             (slo_bench_client_v2.py)
#   - start a GMAX server, run the same trace, stop it
# Each summary.json records environment metadata + trace parameters.
set -euo pipefail

ROOT=/home/jhb/vllm-opt
VENV=$ROOT/.venv
SCRIPTS=$ROOT/scripts
PY=$VENV/bin/python
RESULTS=$ROOT/bench-results/jitserve/multiseed
RATE=${RATE:-2.0}
COUNT=${COUNT:-40}
SLACK=${SLACK:-4.0}
SEEDS=${SEEDS:-"1 2 3"}
EXPECT_VLLM_SHA=${EXPECT_VLLM_SHA:-}
SERVER_ARGS="--served-model-name Qwen3-0.6B --host 127.0.0.1 --port 8000 \
--dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 --max-num-seqs 4 \
--enforce-eager --enable-per-request-metrics"

mkdir -p "$RESULTS"

check_env() {
  echo "===== environment check ====="
  if [ -n "$EXPECT_VLLM_SHA" ]; then
    "$PY" "$SCRIPTS/collect_env_meta.py" --expect-vllm-sha "$EXPECT_VLLM_SHA" \
      > "$RESULTS/env_meta.json"
  else
    "$PY" "$SCRIPTS/collect_env_meta.py" > "$RESULTS/env_meta.json"
  fi
  cat "$RESULTS/env_meta.json"
}

stop_server() {
  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
}

start_server() {
  local name=$1 enabled=$2 seed=$3
  echo "===== starting $name (seed=$seed) ====="
  JITSERVE_ENABLED="$enabled" JITSERVE_CUTOFF=0.8 \
    "$VENV/bin/vllm" serve /home/jhb/huggingface/Qwen3-0.6B \
      $SERVER_ARGS >| "$RESULTS/${name}_s${seed}_server.log" 2>&1 &
  if ! bash "$SCRIPTS/wait_server.sh" 200; then
    echo "server failed"; tail -30 "$RESULTS/${name}_s${seed}_server.log"; exit 1
  fi
}

run_one() {
  local name=$1 enabled=$2 seed=$3 trace=$4
  local out="$RESULTS/${name}_s${seed}.jsonl"
  local summary="$RESULTS/${name}_s${seed}_summary.json"

  start_server "$name" "$enabled" "$seed"
  cd "$RESULTS"
  "$PY" "$SCRIPTS/slo_bench_client_v2.py" --trace "$trace" --output "$out" \
    > "$summary"
  cat "$summary"
  stop_server

  # Merge environment metadata and run parameters into the summary in place.
  "$PY" - "$summary" "$RESULTS/env_meta.json" "$seed" "$trace" <<'PYEOF'
import json, sys, datetime, pathlib
summary_path, env_path, seed, trace = sys.argv[1:5]
summary = json.loads(pathlib.Path(summary_path).read_text())
env = json.loads(pathlib.Path(env_path).read_text())
trace_path = pathlib.Path(trace)
trace_rows = [json.loads(l) for l in trace_path.open() if l.strip()]
summary["environment"] = env
summary["run"] = {
    "seed": int(seed),
    "trace_file": trace_path.name,
    "trace_requests": len(trace_rows),
    "trace_first_offset": trace_rows[0]["target_arrival_offset"] if trace_rows else None,
    "trace_last_offset": trace_rows[-1]["target_arrival_offset"] if trace_rows else None,
    "timestamp": datetime.datetime.now().astimezone().isoformat(),
}
summary["server_args"] = "--dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 --max-num-seqs 4 --enforce-eager --enable-per-request-metrics"
pathlib.Path(summary_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"summary enriched: {summary_path}")
PYEOF
}

check_env

for seed in $SEEDS; do
  trace="$RESULTS/trace_r${RATE}_s${seed}.jsonl"
  echo "===== seed $seed: generating trace ====="
  "$PY" "$SCRIPTS/generate_slo_trace.py" --rate "$RATE" --count "$COUNT" \
    --seed "$seed" --deadline-slack "$SLACK" --output "$trace"

  stop_server
  run_one fcfs 0 "$seed" "$trace"

  stop_server
  run_one gmax 1 "$seed" "$trace"
done

stop_server
echo "===== multiseed pairing complete ====="
ls -la "$RESULTS"
