#!/usr/bin/env python3
"""Pre-generate a deterministic Poisson trace shared by all policies.

Each trace line contains everything needed to reproduce one request:
its target arrival offset, prompt, output budget, SLO budget and seed.
FCFS and GMAX must consume the *same* trace file so the only variable is
the scheduling policy.

Usage:
    python generate_slo_trace.py --rate 2.0 --count 40 --seed 1 \
        --deadline-slack 4.0 --output trace_r2_s1.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

WORKLOADS = [
    {"name": "short", "words": 96, "max_tokens": 64, "slack_factor": 1.0},
    {"name": "medium", "words": 384, "max_tokens": 128, "slack_factor": 1.0},
    {"name": "long", "words": 768, "max_tokens": 256, "slack_factor": 1.2},
    {"name": "decode", "words": 192, "max_tokens": 128, "slack_factor": 1.1},
]

VOCABULARY = [
    "inference", "scheduler", "token", "latency", "throughput", "cache",
    "model", "serving", "request", "deadline", "batch", "gpu", "memory",
    "attention", "decode", "prefill", "quality", "system", "serving",
]


def build_prompt(words: int, seed: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(VOCABULARY) for _ in range(words))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--deadline-slack", type=float, default=4.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.rate <= 0 or args.count < 1 or args.deadline_slack <= 0:
        raise SystemExit("rate, count and deadline-slack must be positive")

    rng = random.Random(args.seed)
    offset = 0.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index in range(args.count):
            offset += rng.expovariate(args.rate)
            spec = rng.choice(WORKLOADS).copy()
            seed = args.seed * 100000 + index
            record = {
                "request_id": f"req_{index:04d}",
                "target_arrival_offset": round(offset, 9),
                "workload_kind": spec["name"],
                "prompt": build_prompt(spec["words"], seed),
                "max_tokens": spec["max_tokens"],
                "slo_type": "deadline",
                "deadline_budget": round(
                    args.deadline_slack * spec["slack_factor"], 9
                ),
                "prompt_seed": seed,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "output": str(args.output),
                "count": args.count,
                "rate": args.rate,
                "seed": args.seed,
                "last_offset": round(offset, 3),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
