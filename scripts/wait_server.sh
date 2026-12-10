#!/usr/bin/env bash
# Wait for the vLLM server to become healthy.
MAX=${1:-90}
for i in $(seq 1 "$MAX"); do
  if curl -s -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo SERVER_READY
    exit 0
  fi
  sleep 1
done
echo NOT_READY
exit 1
