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

from bench_validation import validate_records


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
    """Wait until target arrival, then send one streaming request.

    ``target_perf`` is the single SLO origin.  It comes from the trace, not
    from the moment the event loop happens to wake up, so the client and the
    server deadline (``deadline_wall``) share exactly the same origin.
    """

    # Scheduled arrival from the trace: the only SLO timing origin.
    target_perf = experiment_start_perf + item["target_arrival_offset"]

    # Precise scheduler: sleep until the target time on the event loop.
    delay = target_perf - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    # Actual wake time, recorded for jitter analysis only -- never an origin.
    wake_time = time.perf_counter()

    budget = item["deadline_budget"]
    # Wall-clock absolute deadline; the server converts it to monotonic.
    # Same origin as target_perf (trace offset from experiment start).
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
    server_metrics: dict = {}
    error = None

    try:
        async with session.post(
            f"{base_url}/v1/completions", json=payload, timeout=aiohttp.ClientTimeout(total=300)
        ) as response:
            client_receive_time = time.perf_counter()
            # aiohttp does not raise on 4xx/5xx; fail loudly so a broken server
            # is never silently recorded as a "successful" request.
            if response.status != 200:
                body_text = await response.text()
                raise RuntimeError(f"HTTP {response.status}: {body_text[:500]}")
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
                # --enable-per-request-metrics attaches real server-side
                # per-request timings to the final chunk.
                if chunk.get("metrics"):
                    server_metrics = chunk["metrics"]
                choices = chunk.get("choices") or []
                if choices and choices[0].get("text"):
                    token_times.append(time.perf_counter())
    except Exception as exc:  # noqa: BLE001 - benchmark must survive failures
        client_receive_time = time.perf_counter()
        error = f"{type(exc).__name__}: {exc}"

    finish_time = time.perf_counter()
    first_token = token_times[0] if token_times else None
    intervals = [b - a for a, b in zip(token_times, token_times[1:])]
    tbt_avg = statistics.fmean(intervals) if intervals else None

    # Three DISTINCT first-token concepts -- never conflate them:
    #  1. e2e TTFT from the trace target (the SLO origin): dispatch scheduling
    #     + transport + server queue + prefill.  This is the user-visible one.
    #  2. e2e TTFT from actual dispatch: same but without client scheduling delay.
    #  3. response-header -> first token: what the old `ttft` field measured
    #     (prefill + streaming transport only).  Kept under an explicit name.
    # The server's own TTFT is `server_time_to_first_token_ms` (pure engine).
    e2e_ttft_from_target_ms = (
        (first_token - target_perf) * 1000.0 if first_token is not None else None
    )
    e2e_ttft_from_dispatch_ms = (
        (first_token - dispatch_time) * 1000.0 if first_token is not None else None
    )
    response_header_to_first_token_ms = (
        (first_token - client_receive_time) * 1000.0 if first_token is not None else None
    )

    return {
        "request_id": item["request_id"],
        "workload_kind": item["workload_kind"],
        "target_arrival_offset": item["target_arrival_offset"],
        # Trace-scheduled arrival: the single SLO origin.
        "target_perf": target_perf,
        "wake_time": wake_time,
        "dispatch_time": dispatch_time,
        "client_receive_time": client_receive_time,
        "first_token_time": first_token,
        # Deprecated: old `ttft` meant response-header -> first token.
        # Use the explicit e2e_* fields or response_header_to_first_token_ms.
        "e2e_ttft_from_target_ms": e2e_ttft_from_target_ms,
        "e2e_ttft_from_dispatch_ms": e2e_ttft_from_dispatch_ms,
        "finish_time": finish_time,
        "deadline_budget": budget,
        "deadline_wall": deadline_wall,
        "client_wake_jitter_ms": (wake_time - target_perf) * 1000.0,
        "client_scheduling_delay_ms": (dispatch_time - target_perf) * 1000.0,
        # dispatch_time -> arrival of HTTP response headers.  Not pure network
        # transfer: it includes server-side admission up to header flush.
        "dispatch_to_headers_ms": (client_receive_time - dispatch_time) * 1000.0,
        "response_header_to_first_token_ms": response_header_to_first_token_ms,
        # Real vLLM per-request metrics (present when the server is started
        # with --enable-per-request-metrics).
        "server_queue_time_ms": server_metrics.get("queue_time_ms"),
        "server_time_to_first_token_ms": server_metrics.get("time_to_first_token_ms"),
        "server_generation_time_ms": server_metrics.get("generation_time_ms"),
        "server_mean_itl_ms": server_metrics.get("mean_itl_ms"),
        "e2e_from_target_ms": (finish_time - target_perf) * 1000.0,
        "e2e_from_dispatch_ms": (finish_time - dispatch_time) * 1000.0,
        "prompt_tokens": prompt_tokens,
        "output_tokens": completion_tokens or len(token_times),
        # tbt_avg is the client-side mean inter-token latency, in seconds.
        # TPOT (time per output token) differs by at most one token interval;
        # we keep the raw value and its server counterpart for aggregation.
        "tbt_avg_ms": tbt_avg * 1000.0 if tbt_avg is not None else None,
        "token_times": token_times,
        "slo_type": "deadline",
        # SLO is evaluated against the trace-scheduled arrival, the same origin
        # the server uses for deadline_wall.
        "slo_met": error is None and (finish_time - target_perf) <= budget,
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

    # Experiment wall window: first scheduled arrival to last completion.
    # This is the denominator for all rate metrics.  Using the trace origin
    # (not wall time of the process) keeps FCFS/GMAX comparable.
    targets = [r["target_perf"] for r in records if r.get("target_perf") is not None]
    finishes = [r["finish_time"] for r in records if r.get("finish_time") is not None]
    duration_s = (max(finishes) - min(targets)) if targets and finishes else None
    if duration_s is not None and duration_s <= 0:
        duration_s = None

    total_output = sum(r.get("output_tokens", 0) for r in succeeded)
    goodput = sum(r.get("output_tokens", 0) for r in met)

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
        "goodput_tokens": goodput,
        "total_output_tokens": total_output,
        # Rate metrics over the measured experiment window.
        "experiment_duration_s": duration_s,
        "output_tokens_per_s": total_output / duration_s if duration_s else None,
        "requests_per_s": len(succeeded) / duration_s if duration_s else None,
        "goodput_tokens_per_s": goodput / duration_s if duration_s else None,
        "client_scheduling_delay_p95_ms": percentile(
            [r["client_scheduling_delay_ms"] for r in succeeded], 0.95
        ),
        "client_wake_jitter_p95_ms": percentile(
            [r["client_wake_jitter_ms"] for r in succeeded], 0.95
        ),
        # TTFT: true end-to-end (from trace target) vs server-internal.
        "e2e_ttft_from_target_p50_ms": percentile(
            [r["e2e_ttft_from_target_ms"] for r in succeeded
             if r.get("e2e_ttft_from_target_ms") is not None], 0.50
        ),
        "e2e_ttft_from_target_p95_ms": percentile(
            [r["e2e_ttft_from_target_ms"] for r in succeeded
             if r.get("e2e_ttft_from_target_ms") is not None], 0.95
        ),
        "e2e_ttft_from_dispatch_p95_ms": percentile(
            [r["e2e_ttft_from_dispatch_ms"] for r in succeeded
             if r.get("e2e_ttft_from_dispatch_ms") is not None], 0.95
        ),
        # Old, explicitly-named field: response header -> first token.
        "response_header_to_first_token_p95_ms": percentile(
            [r["response_header_to_first_token_ms"] for r in succeeded
             if r.get("response_header_to_first_token_ms") is not None], 0.95
        ),
        # TPOT / ITL: client-side observed inter-token latency and the
        # server-reported mean ITL, both at P50 and P95.
        "client_itl_p50_ms": percentile(
            [r["tbt_avg_ms"] for r in succeeded if r.get("tbt_avg_ms") is not None], 0.50
        ),
        "client_itl_p95_ms": percentile(
            [r["tbt_avg_ms"] for r in succeeded if r.get("tbt_avg_ms") is not None], 0.95
        ),
        "server_mean_itl_p50_ms": percentile(
            [r["server_mean_itl_ms"] for r in succeeded
             if r.get("server_mean_itl_ms") is not None], 0.50
        ),
        # Real server-side metrics; null when the server was started without
        # --enable-per-request-metrics.
        "server_queue_time_p50_ms": percentile(
            [r["server_queue_time_ms"] for r in succeeded
             if r.get("server_queue_time_ms") is not None], 0.50
        ),
        "server_queue_time_p95_ms": percentile(
            [r["server_queue_time_ms"] for r in succeeded
             if r.get("server_queue_time_ms") is not None], 0.95
        ),
        "server_ttft_p50_ms": percentile(
            [r["server_time_to_first_token_ms"] for r in succeeded
             if r.get("server_time_to_first_token_ms") is not None], 0.50
        ),
        "server_ttft_p95_ms": percentile(
            [r["server_time_to_first_token_ms"] for r in succeeded
             if r.get("server_time_to_first_token_ms") is not None], 0.95
        ),
        "server_mean_itl_p95_ms": percentile(
            [r["server_mean_itl_ms"] for r in succeeded
             if r.get("server_mean_itl_ms") is not None], 0.95
        ),
        "server_generation_time_p95_ms": percentile(
            [r["server_generation_time_ms"] for r in succeeded
             if r.get("server_generation_time_ms") is not None], 0.95
        ),
        "dispatch_to_headers_p95_ms": percentile(
            [r["dispatch_to_headers_ms"] for r in succeeded], 0.95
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
    parser.add_argument(
        "--no-require-metrics",
        action="store_true",
        help="allow runs without --enable-per-request-metrics (metrics may be null)",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="aggregate even if the completeness check fails",
    )
    args = parser.parse_args()

    trace = load_trace(args.trace)
    if not trace:
        raise SystemExit("empty trace")

    records = asyncio.run(run(args, trace))
    records.sort(key=lambda item: item["request_id"])

    validation = validate_records(
        records, expect_metrics=not args.no_require_metrics
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            serializable = dict(record)
            serializable["token_times"] = [round(t, 6) for t in record["token_times"]]
            handle.write(json.dumps(serializable, ensure_ascii=False) + "\n")

    summary = summarize(records, args.output)
    summary["validation"] = validation
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not validation["ok"]:
        message = "completeness check failed: " + "; ".join(validation["problems"])
        if args.allow_incomplete:
            print(f"WARNING: {message}")
        else:
            raise SystemExit(message)


if __name__ == "__main__":
    main()
