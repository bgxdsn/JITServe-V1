#!/usr/bin/env python3
"""Concurrent SLO benchmark client for JITServe-V1.

Sends streaming OpenAI completion requests with SLO metadata in ``vllm_xargs``
and writes request-level JSONL with per-token timestamps.

Run inside WSL with the venv python, e.g.:

    /home/jhb/vllm-opt/.venv/bin/python slo_bench_client.py \
      --rate 2.0 --count 60 --deadline-slack 4.0 \
      --output /home/jhb/vllm-opt/bench-results/gmax_r2.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORKLOADS = [
    {"name": "short", "words": 96, "max_tokens": 64, "slack_factor": 1.0},
    {"name": "medium", "words": 384, "max_tokens": 128, "slack_factor": 1.0},
    {"name": "long", "words": 768, "max_tokens": 256, "slack_factor": 1.2},
    {"name": "decode", "words": 192, "max_tokens": 128, "slack_factor": 1.1},
]


def build_prompt(words: int, seed: int) -> str:
    rng = random.Random(seed)
    vocabulary = [
        "inference", "scheduler", "token", "latency", "throughput", "cache",
        "model", "serving", "request", "deadline", "batch", "gpu", "memory",
        "attention", "decode", "prefill", "quality", "system", "serving",
    ]
    return " ".join(rng.choice(vocabulary) for _ in range(words))


def send_request(
    base_url: str,
    model: str,
    request_id: str,
    spec: dict,
    deadline_slack: float,
) -> dict:
    """Send one streaming request and return its timing record."""

    arrival = time.perf_counter()
    payload = {
        "model": model,
        "prompt": build_prompt(spec["words"], spec.get("seed", 0)),
        "max_tokens": spec["max_tokens"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "vllm_xargs": {
            "jitserve_slo": json.dumps(
                {
                    "slo_type": "deadline",
                    "deadline_slack": deadline_slack * spec["slack_factor"],
                }
            )
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    token_times: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    error = None

    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                choices = chunk.get("choices") or []
                if choices and choices[0].get("text"):
                    token_times.append(time.perf_counter())
    except Exception as exc:  # noqa: BLE001 - benchmark must survive failures
        error = f"{type(exc).__name__}: {exc}"

    finish = time.perf_counter()
    ttft = token_times[0] - arrival if token_times else None
    intervals = [b - a for a, b in zip(token_times, token_times[1:])]
    tbt_avg = statistics.fmean(intervals) if intervals else None

    return {
        "request_id": request_id,
        "workload_kind": spec["name"],
        "arrival_time": arrival,
        "first_token_time": token_times[0] if token_times else None,
        "finish_time": finish,
        "prompt_tokens": prompt_tokens,
        "output_tokens": completion_tokens or len(token_times),
        "ttft": ttft,
        "tbt_avg": tbt_avg,
        "token_times": token_times,
        "deadline_slack": deadline_slack * spec["slack_factor"],
        "slo_type": "deadline",
        "slo_met": error is None and ttft is not None and (finish - arrival) <= deadline_slack * spec["slack_factor"],
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="Qwen3-0.6B")
    parser.add_argument("--rate", type=float, default=2.0, help="Poisson arrival rate (req/s)")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--deadline-slack", type=float, default=4.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.rate <= 0 or args.count < 1 or args.deadline_slack <= 0:
        raise SystemExit("rate, count and deadline-slack must be positive")

    rng = random.Random(args.seed)
    base_url = f"http://{args.host}:{args.port}"
    specs: list[tuple[str, dict, float]] = []
    now = 0.0
    for index in range(args.count):
        now += rng.expovariate(args.rate)
        spec = rng.choice(WORKLOADS).copy()
        spec["seed"] = args.seed + index
        specs.append((f"req_{index:04d}", spec, now))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    lock = threading.Lock()

    def run_one(request_id: str, spec: dict) -> dict:
        return send_request(base_url, args.model, request_id, spec, args.deadline_slack)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = []
        for request_id, spec, arrival_offset in specs:
            target = started + arrival_offset
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(executor.submit(run_one, request_id, spec))
        for future in as_completed(futures):
            record = future.result()
            with lock:
                records.append(record)

    records.sort(key=lambda item: item["request_id"])
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            serializable = dict(record)
            serializable["token_times"] = [round(t, 6) for t in record["token_times"]]
            handle.write(json.dumps(serializable, ensure_ascii=False) + "\n")

    succeeded = [record for record in records if not record["error"]]
    met = [record for record in succeeded if record["slo_met"]]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "requests": len(records),
                "succeeded": len(succeeded),
                "slo_met": len(met),
                "slo_attainment": len(met) / len(succeeded) if succeeded else 0.0,
                "goodput_tokens": sum(record["output_tokens"] for record in met),
                "total_output_tokens": sum(record["output_tokens"] for record in succeeded),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
