#!/usr/bin/env bash
# Re-run FCFS vs GMAX with the fixed v2 trace-driven benchmark (single seed).
#
# All helper scripts come from $JITSERVE_REPO/scripts -- the same committed
# toolchain used by run_multiseed_pair_wsl.sh.  There is no second copy.
#
# Required environment (set -u):
#   JITSERVE_REPO         path to the JITServe-V1 worktree (must be CLEAN)
#   VLLM_REPO             path to the vLLM fork worktree (must be CLEAN)
#   EXPECT_JITSERVE_SHA   expected JITServe-V1 HEAD
#   EXPECT_VLLM_SHA       expected vLLM fork HEAD
set -euo pipefail

: "${JITSERVE_REPO:?set JITSERVE_REPO to the JITServe-V1 worktree path}"
: "${VLLM_REPO:?set VLLM_REPO to the vLLM fork worktree path}"
: "${EXPECT_JITSERVE_SHA:?set EXPECT_JITSERVE_SHA to the expected JITServe-V1 commit}"
: "${EXPECT_VLLM_SHA:?set EXPECT_VLLM_SHA to the expected vLLM fork commit}"

ROOT=/home/jhb/vllm-opt
VENV=$ROOT/.venv
SCRIPTS="$JITSERVE_REPO/scripts"
RESULTS=$ROOT/bench-results/jitserve/v2
PY=$VENV/bin/python
TRACE=$RESULTS/trace_r2_s${SEED:-1}.jsonl
RATE=${RATE:-2.0}
COUNT=${COUNT:-40}
SEED=${SEED:-1}
SLACK=${SLACK:-4.0}
MODEL_NAME=${MODEL_NAME:-Qwen3-0.6B}
DTYPE=${DTYPE:-half}

mkdir -p "$RESULTS"

# Verify both worktrees are CLEAN and pinned to the expected commits.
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
  local name=$1 enabled=$2
  echo "===== starting $name ====="
  JITSERVE_ENABLED="$enabled" JITSERVE_CUTOFF=0.8 \
    "$VENV/bin/vllm" serve "/home/jhb/huggingface/${MODEL_NAME}" \
      --served-model-name "$MODEL_NAME" --host 127.0.0.1 --port 8000 \
      --dtype "$DTYPE" --max-model-len 2048 --gpu-memory-utilization 0.75 \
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
"$PY" "$SCRIPTS/slo_bench_client_v2.py" --model "$MODEL_NAME" --trace "$TRACE" \
  --output fcfs_v2.jsonl > fcfs_v2_summary.json
cat fcfs_v2_summary.json

# 3. GMAX
stop_server
start_server gmax 1
cd "$RESULTS"
"$PY" "$SCRIPTS/slo_bench_client_v2.py" --model "$MODEL_NAME" --trace "$TRACE" \
  --output gmax_v2.jsonl > gmax_v2_summary.json
cat gmax_v2_summary.json

stop_server
echo "===== v2 re-run complete ====="
ls -la "$RESULTS"
