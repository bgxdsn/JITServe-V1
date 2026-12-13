#!/usr/bin/env bash
# Paired FCFS vs GMAX across multiple seeds, with alternated policy order.
#
# Alternating the order removes "always warm the second policy" bias:
#   seed=1: FCFS -> GMAX
#   seed=2: GMAX -> FCFS
#   seed=3: FCFS -> GMAX
#   seed=4: GMAX -> FCFS
#
# ALL helper scripts are executed from "$JITSERVE_REPO/scripts" -- there is no
# second copy of the toolchain, so what runs is exactly what is committed.
#
# Required environment:
#   JITSERVE_REPO         path to the JITServe-V1 worktree (must be CLEAN)
#   EXPECT_JITSERVE_SHA   expected commit of that worktree
#   EXPECT_VLLM_SHA       expected commit of the vLLM fork
set -euo pipefail

VENV=${VENV:-/home/jhb/vllm-opt/.venv}
PY=${VENV}/bin/python
VLLM_REPO=${VLLM_REPO:-/home/jhb/vllm-opt/vllm-src}
MODEL_PATH=${MODEL_PATH:-/home/jhb/huggingface/Qwen3-0.6B}
RESULTS=${RESULTS:-/home/jhb/vllm-opt/bench-results/jitserve/multiseed}

RATE=${RATE:-2.0}
COUNT=${COUNT:-40}
SLACK=${SLACK:-4.0}
SEEDS=${SEEDS:-"1 2 3 4"}
WARMUP=${WARMUP:-4}
CONCURRENCY=${CONCURRENCY:-64}
MODEL_NAME=${MODEL_NAME:-Qwen3-0.6B}
DTYPE=${DTYPE:-half}

# Repositories and pinned commits are REQUIRED -- no silent defaults.
: "${JITSERVE_REPO:?set JITSERVE_REPO to the JITServe-V1 worktree path}"
: "${EXPECT_JITSERVE_SHA:?set EXPECT_JITSERVE_SHA to the expected JITServe-V1 commit}"
: "${EXPECT_VLLM_SHA:?set EXPECT_VLLM_SHA to the expected vLLM fork commit}"

# Execute the committed toolchain, never an out-of-tree copy.
SCRIPTS="$JITSERVE_REPO/scripts"
for required in collect_env_meta.py generate_slo_trace.py slo_bench_client_v2.py \
                bench_validation.py summarize_multiseed.py wait_server.sh; do
  if [ ! -f "$SCRIPTS/$required" ]; then
    echo "ERROR: missing $SCRIPTS/$required" >&2
    exit 2
  fi
done

CUTOFF=${JITSERVE_CUTOFF:-0.8}
SERVER_ARGS="--served-model-name ${MODEL_NAME} --host 127.0.0.1 --port 8000 \
--dtype ${DTYPE} --max-model-len 2048 --gpu-memory-utilization 0.75 \
--max-num-seqs 4 --enforce-eager --enable-per-request-metrics"

mkdir -p "$RESULTS"

echo "===== environment check ====="
"$PY" "$SCRIPTS/collect_env_meta.py" \
  --vllm-repo "$VLLM_REPO" \
  --jitserve-repo "$JITSERVE_REPO" \
  --expect-vllm-sha "$EXPECT_VLLM_SHA" \
  --expect-jitserve-sha "$EXPECT_JITSERVE_SHA" \
  --model-name "$MODEL_NAME" \
  --served-dtype "$DTYPE" \
  > "$RESULTS/env_meta.json"
cat "$RESULTS/env_meta.json"

stop_server() {
  pkill -f 'vllm serve' 2>/dev/null || true
  pkill -f 'VLLM::EngineCore' 2>/dev/null || true
  sleep 3
}

start_server() {
  local name=$1 enabled=$2 seed=$3
  echo "===== starting $name (seed=$seed) ====="
  JITSERVE_ENABLED="$enabled" JITSERVE_CUTOFF="$CUTOFF" \
    "$VENV/bin/vllm" serve "$MODEL_PATH" \
      $SERVER_ARGS >| "$RESULTS/${name}_s${seed}_server.log" 2>&1 &
  if ! bash "$SCRIPTS/wait_server.sh" 200; then
    echo "server failed"; tail -30 "$RESULTS/${name}_s${seed}_server.log"; exit 1
  fi
}

warmup() {
  # Identical warm-up for both policies. A failed warm-up is fatal: it would
  # silently measure a cold engine.
  echo "===== warmup ($WARMUP requests) ====="
  local ok=0 code
  for _ in $(seq 1 "$WARMUP"); do
    code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' \
        http://127.0.0.1:8000/v1/completions \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"${MODEL_NAME}\",\"prompt\":\"warmup latency token\",\"max_tokens\":16,\"temperature\":0}" || true)
    if [ "$code" = "200" ]; then
      ok=$((ok + 1))
    fi
  done
  echo "warmup succeeded: $ok/$WARMUP"
  if [ "$ok" -ne "$WARMUP" ]; then
    echo "ERROR: warmup failed ($ok/$WARMUP); aborting to avoid a cold measurement" >&2
    exit 1
  fi
}

run_one() {
  local name=$1 enabled=$2 seed=$3 trace=$4
  local out="$RESULTS/${name}_s${seed}.jsonl"
  local summary="$RESULTS/${name}_s${seed}_summary.json"

  start_server "$name" "$enabled" "$seed"
  warmup

  # Sample GPU for the whole measured window.  The collector is stopped right
  # after the client finishes; timestamps let the aggregator clip to the exact
  # first-arrival -> last-completion interval.
  local gpu_csv="$RESULTS/${name}_s${seed}_gpu.jsonl"
  "$PY" "$SCRIPTS/collect_gpu_metrics.py" --output "$gpu_csv" \
    --interval "${GPU_SAMPLE_INTERVAL:-0.5}" --duration 600 \
    > "$RESULTS/${name}_s${seed}_gpu_collect.log" 2>&1 &
  local gpu_pid=$!

  cd "$RESULTS"
  "$PY" "$SCRIPTS/slo_bench_client_v2.py" --trace "$trace" --output "$out" \
    --concurrency "$CONCURRENCY" > "$summary"
  kill "$gpu_pid" 2>/dev/null || true
  wait "$gpu_pid" 2>/dev/null || true
  cat "$summary"
  stop_server

  # Parse scheduler overhead from this run's server log (GMAX only; for FCFS
  # the parser produces zero events).
  "$PY" "$SCRIPTS/parse_scheduler_overhead.py" \
    --log "$RESULTS/${name}_s${seed}_server.log" \
    --summary "$summary" --inplace \
    > "$RESULTS/${name}_s${seed}_overhead.log" 2>&1 || true

  "$PY" - "$summary" "$RESULTS/env_meta.json" "$seed" "$trace" \
        "$name" "$enabled" "$CUTOFF" "$RATE" "$COUNT" "$SLACK" \
        "$CONCURRENCY" "$SERVER_ARGS" "$WARMUP" <<'PYEOF'
import json, sys, datetime, hashlib, pathlib
(summary_path, env_path, seed, trace, policy, enabled, cutoff,
 rate, count, slack, concurrency, server_args, warmup) = sys.argv[1:14]
summary = json.loads(pathlib.Path(summary_path).read_text())
env = json.loads(pathlib.Path(env_path).read_text())
trace_path = pathlib.Path(trace)
trace_rows = [json.loads(l) for l in trace_path.open() if l.strip()]
summary["environment"] = env
summary["policy"] = {
    "name": policy,
    "JITSERVE_ENABLED": int(enabled),
    "JITSERVE_CUTOFF": float(cutoff),
}
summary["load"] = {
    "rate": float(rate),
    "count": int(count),
    "deadline_slack": float(slack),
    "client_concurrency": int(concurrency),
    "warmup_requests": int(warmup),
}
# Record the trace digest so a later aggregation can verify that both
# policies consumed byte-identical input without needing the trace on disk.
trace_sha256 = hashlib.sha256(trace_path.read_bytes()).hexdigest()
summary["run"] = {
    "seed": int(seed),
    "gpu_samples_file": f"{policy}_s{seed}_gpu.jsonl",
    "trace_file": trace_path.name,
    "trace_sha256": trace_sha256,
    "trace_requests": len(trace_rows),
    "trace_first_offset": trace_rows[0]["target_arrival_offset"] if trace_rows else None,
    "trace_last_offset": trace_rows[-1]["target_arrival_offset"] if trace_rows else None,
    "timestamp": datetime.datetime.now().astimezone().isoformat(),
}
summary["server_args"] = server_args
pathlib.Path(summary_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"summary enriched: {summary_path}")
PYEOF
}

for seed in $SEEDS; do
  trace="$RESULTS/trace_r${RATE}_s${seed}.jsonl"
  echo "===== seed $seed: generating trace ====="
  "$PY" "$SCRIPTS/generate_slo_trace.py" --rate "$RATE" --count "$COUNT" \
    --seed "$seed" --deadline-slack "$SLACK" --output "$trace"

  # Alternate policy order by seed parity to cancel warm-up ordering bias.
  if [ $((seed % 2)) -eq 1 ]; then
    order=(fcfs:0 gmax:1)
  else
    order=(gmax:1 fcfs:0)
  fi
  echo "===== seed $seed: order ${order[*]} ====="

  for item in "${order[@]}"; do
    name=${item%%:*}
    enabled=${item##*:}
    stop_server
    run_one "$name" "$enabled" "$seed" "$trace"
  done
done

stop_server
echo "===== multiseed pairing complete ====="
ls -la "$RESULTS"
