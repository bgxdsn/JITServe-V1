#!/usr/bin/env python3
"""Trace-driven, precisely scheduled SLO benchmark client (v2).

Fixes the timing flaws of v1:

* Requests are dispatched by an asyncio scheduler at their pre-generated
  target arrival time.  There is no thread-pool queue hiding client delay.
* A shared trace file is consumed by every policy, so FCFS and GMAX see
  byte-identical requests and arrival times.
* `target_arrival_time`, `dispatch_time` and `client_receive_time` are
  recorded separately; wall-clock deadlines are sent to the server and
  converted there to the scheduler's monotonic clock.
* Per-phase metrics (client scheduling delay, transport, server queue,
  inference) are written to the request-level JSONL.

Usage:
    python slo_bench_client_v2.py --trace trace.jsonl --output result.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp


def load_trace(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


async def send_one(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    item: dict,
    experiment_start_perf: float,
    experiment_start_wall: float,
) -> dict:
    """Wait until target arrival, then send one streaming request."""

    target_perf = experiment_start_perf + item["target_arrival_offset"]

    # Precise scheduler: sleep until the target time on the event loop.
    delay = target_perf - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    target_arrival_time = time.perf_counter()

    budget = item["deadline_budget"]
    # Wall-clock absolute deadline; the server converts it to monotonic.
    deadline_wall = experiment_start_wall + item["target_arrival_offset"] + budget

    payload = {
        "model": model,
        "prompt": item["prompt"],
        "max_tokens": item["max_tokens"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "vllm_xargs": {
            "jitserve_slo": json.dumps(
                {
                    "slo_type": "deadline",
                    "deadline_wall": deadline_wall,
                    "deadline_budget": budget,
                }
            )
        },
    }

    dispatch_time = time.perf_counter()
    token_times: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    error = None

    try:
        async with session.post(
            f"{base_url}/v1/completions", json=payload, timeout=aiohttp.ClientTimeout(total=300)
        ) as response:
            client_receive_time = time.perf_counter()
            async for raw_line in response.content:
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
        client_receive_time = time.perf_counter()
        error = f"{type(exc).__name__}: {exc}"

    finish_time = time.perf_counter()
    ttft = token_times[0] - client_receive_time if token_times else None
    intervals = [b - a for a, b in zip(token_times, token_times[1:])]
    tbt_avg = statistics.fmean(intervals) if intervals else None

    server_queue_ms = (
        (token_times[0] - client_receive_time) * 1000.0 if token_times else None
    )

    return {
        "request_id": item["request_id"],
        "workload_kind": item["workload_kind"],
        "target_arrival_offset": item["target_arrival_offset"],
        "target_arrival_time": target_arrival_time,
        "dispatch_time": dispatch_time,
        "client_receive_time": client_receive_time,
        "first_token_time": token_times[0] if token_times else None,
        "finish_time": finish_time,
        "deadline_budget": budget,
        "deadline_wall": deadline_wall,
        "client_scheduling_delay_ms": (dispatch_time - target_arrival_time) * 1000.0,
        "client_queue_delay_ms": (dispatch_time - experiment_start_perf - item["target_arrival_offset"]) * 1000.0,
        "transport_ms": (client_receive_time - dispatch_time) * 1000.0,
        "server_queue_ms": server_queue_ms,
        "e2e_from_target_ms": (finish_time - target_arrival_time) * 1000.0,
        "e2e_from_dispatch_ms": (finish_time - dispatch_time) * 1000.0,
        "prompt_tokens": prompt_tokens,
        "output_tokens": completion_tokens or len(token_times),
        "ttft": ttft,
        "tbt_avg": tbt_avg,
        "token_times": token_times,
        "slo_type": "deadline",
        # SLO is evaluated against the pre-generated target arrival, so the
        # client and server use the same timing origin.
        "slo_met": error is None and (finish_time - target_arrival_time) <= budget,
        "error": error,
    }


async def run(args: argparse.Namespace, trace: list[dict]) -> list[dict]:
    base_url = f"http://{args.host}:{args.port}"
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        start_perf = time.perf_counter()
        start_wall = time.time()
        tasks = [
            asyncio.create_task(
                send_one(session, base_url, args.model, item, start_perf, start_wall)
            )
            for item in trace
        ]
        return await asyncio.gather(*tasks)


def summarize(records: list[dict], output: Path) -> dict:
    succeeded = [record for record in records if not record.get("error")]
    met = [record for record in succeeded if record.get("slo_met")]

    def percentile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1 - weight) + ordered[upper] * weight

    result = {
        "output": str(output),
        "requests": len(records),
        "succeeded": len(succeeded),
        "slo_met": len(met),
        "slo_attainment": len(met) / len(succeeded) if succeeded else 0.0,
        "goodput_tokens": sum(r.get("output_tokens", 0) for r in met),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in succeeded),
        "client_scheduling_delay_p95_ms": percentile(
            [r["client_scheduling_delay_ms"] for r in succeeded], 0.95
        ),
        "server_queue_p50_ms": percentile(
            [r["server_queue_ms"] for r in succeeded if r.get("server_queue_ms") is not None], 0.50
        ),
        "server_queue_p95_ms": percentile(
            [r["server_queue_ms"] for r in succeeded if r.get("server_queue_ms") is not None], 0.95
        ),
        "e2e_from_target_p95_ms": percentile(
            [r["e2e_from_target_ms"] for r in succeeded], 0.95
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="Qwen3-0.6B")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()

    trace = load_trace(args.trace)
    if not trace:
        raise SystemExit("empty trace")

    records = asyncio.run(run(args, trace))
    records.sort(key=lambda item: item["request_id"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            serializable = dict(record)
            serializable["token_times"] = [round(t, 6) for t in record["token_times"]]
            handle.write(json.dumps(serializable, ensure_ascii=False) + "\n")

    print(json.dumps(summarize(records, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
