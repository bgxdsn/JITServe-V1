from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

KINDS = [
    {"name": "short", "prompt_len": 128, "output_len": 64, "deadline_slack": 2.0},
    {"name": "medium", "prompt_len": 512, "output_len": 128, "deadline_slack": 4.0},
    {"name": "long", "prompt_len": 1024, "output_len": 256, "deadline_slack": 8.0},
    {"name": "decode", "prompt_len": 256, "output_len": 128, "deadline_slack": 5.0},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic Poisson-arrival trace.")
    parser.add_argument("--rate", type=float, default=1.0, help="requests per second")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/traces/generated_trace.jsonl"),
    )
    args = parser.parse_args()

    if args.rate <= 0:
        raise SystemExit("--rate must be > 0")
    if args.count < 1:
        raise SystemExit("--count must be >= 1")

    random.seed(args.seed)
    now = 0.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as handle:
        for index in range(args.count):
            now += random.expovariate(args.rate)
            kind = random.choice(KINDS)
            arrival = round(now, 6)
            record = {
                "request_id": f"req_{index:04d}",
                "arrival_time": arrival,
                "prompt_len": kind["prompt_len"],
                "output_len_est": kind["output_len"],
                "deadline": round(arrival + kind["deadline_slack"], 6),
                "slo_type": "deadline",
                "workload_kind": kind["name"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"wrote {args.count} requests to {args.output}")


if __name__ == "__main__":
    main()
