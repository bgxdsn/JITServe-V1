#!/usr/bin/env python3
"""Parse JITServe GMAX scheduler-overhead events from a vLLM server log.

The vLLM bridge emits one line per WAITING-queue reorder:

    JITServe GMAX reorder: candidates=N slots=[...] selected=[...] \
        before=[...] after=[...] reordered_count=M overhead_ms=X

This tool turns those lines into per-run P50/P95/P100 statistics for
candidate count, actually-reordered count and scheduler wall time.  It never
modifies the server log; it writes an augmented copy of the summary JSON.

Usage:
    python parse_scheduler_overhead.py --log gmax_s1_server.log \
        --summary gmax_s1_summary.json --inplace
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
from pathlib import Path

LINE_RE = re.compile(
    r"JITServe GMAX reorder: candidates=(\d+) slots=(\[[^\]]*\]) "
    r"selected=(\[[^\]]*\]) before=(\[[^\]]*\]) after=(\[[^\]]*\])"
    r"(?: reordered_count=(\d+))?(?: overhead_ms=([0-9.eE+-]+))?"
)


def parse_log(path: Path) -> list[dict]:
    events: list[dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = LINE_RE.search(line)
            if not match:
                continue
            candidates = int(match.group(1))
            before = ast.literal_eval(match.group(4))
            after = ast.literal_eval(match.group(5))
            reordered = (
                int(match.group(6))
                if match.group(6) is not None
                else sum(a != b for a, b in zip(before, after))
            )
            events.append(
                {
                    "candidates": candidates,
                    "selected": len(ast.literal_eval(match.group(3))),
                    "reordered_count": reordered,
                    "overhead_ms": float(match.group(7)) if match.group(7) else None,
                }
            )
    return events


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarise_events(events: list[dict]) -> dict:
    candidates = [e["candidates"] for e in events]
    reordered = [e["reordered_count"] for e in events]
    overhead = [e["overhead_ms"] for e in events if e.get("overhead_ms") is not None]

    result: dict = {
        "events": len(events),
        "candidates_p50": percentile(candidates, 0.50),
        "candidates_p95": percentile(candidates, 0.95),
        "reordered_count_p50": percentile(reordered, 0.50),
        "reordered_count_p95": percentile(reordered, 0.95),
        "reordered_count_total": sum(reordered),
    }
    if overhead:
        result.update(
            {
                "overhead_ms_p50": percentile(overhead, 0.50),
                "overhead_ms_p95": percentile(overhead, 0.95),
                "overhead_ms_p100": max(overhead),
                "overhead_ms_mean": statistics.fmean(overhead),
                "overhead_samples": len(overhead),
            }
        )
    else:
        result.update(
            {
                "overhead_ms_p50": None,
                "overhead_ms_p95": None,
                "overhead_ms_p100": None,
                "overhead_ms_mean": None,
                "overhead_samples": 0,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--inplace", action="store_true")
    args = parser.parse_args()

    events = parse_log(args.log)
    stats = summarise_events(events)

    with args.summary.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    summary["scheduler_overhead"] = stats

    output = args.summary if args.inplace else args.summary.with_suffix(".overhead.json")
    with output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
