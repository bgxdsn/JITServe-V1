#!/usr/bin/env python3
"""Compute Goodput/SLO/latency metrics from request-level JSONL logs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="request-level JSONL")
    parser.add_argument("--output", type=Path, help="optional metrics JSON output")
    args = parser.parse_args()

    records = []
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))

    succeeded = [record for record in records if not record.get("error")]
    met = [record for record in succeeded if record.get("slo_met")]

    ttfts = [
        record["ttft"] for record in succeeded
        if record.get("ttft") is not None
    ]
    tbts = [
        interval
        for record in succeeded
        for a, b in zip(record.get("token_times", []), record.get("token_times", [])[1:])
        if b >= a
        for interval in [b - a]
    ]
    e2e = [
        record["finish_time"] - record["arrival_time"]
        for record in succeeded
    ]

    arrivals = [record["arrival_time"] for record in succeeded]
    finishes = [record["finish_time"] for record in succeeded]
    window = max(finishes) - min(arrivals) if arrivals and finishes else 1.0
    if window <= 0:
        window = 1.0

    metrics = {
        "policy": args.input.stem,
        "requests": len(records),
        "succeeded": len(succeeded),
        "slo_met_requests": len(met),
        "slo_attainment": len(met) / len(succeeded) if succeeded else 0.0,
        "goodput_tokens": sum(record.get("output_tokens", 0) for record in met),
        "total_output_tokens": sum(record.get("output_tokens", 0) for record in succeeded),
        "goodput_tokens_per_s": sum(record.get("output_tokens", 0) for record in met) / window,
        "output_tokens_per_s": sum(record.get("output_tokens", 0) for record in succeeded) / window,
        "window_seconds": window,
        "ttft_p50_ms": (percentile(ttfts, 0.50) or 0.0) * 1000,
        "ttft_p95_ms": (percentile(ttfts, 0.95) or 0.0) * 1000,
        "ttft_p99_ms": (percentile(ttfts, 0.99) or 0.0) * 1000,
        "tbt_p50_ms": (percentile(tbts, 0.50) or 0.0) * 1000,
        "tbt_p95_ms": (percentile(tbts, 0.95) or 0.0) * 1000,
        "e2e_p95_ms": (percentile(e2e, 0.95) or 0.0) * 1000,
        "e2e_p99_ms": (percentile(e2e, 0.99) or 0.0) * 1000,
    }

    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
