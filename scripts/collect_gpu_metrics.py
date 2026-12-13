#!/usr/bin/env python3
"""Sample nvidia-smi CSV at a fixed interval for GPU util/memory/power.

Designed to run alongside one benchmark run.  Every sample carries a Unix
timestamp so the aggregator can align samples to the exact experiment window
(from the first scheduled arrival to the last completion).

Usage:
    python collect_gpu_metrics.py --output run_gpu.jsonl \
        --interval 0.5 --duration 180
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

QUERY = "timestamp,utilization.gpu,memory.used,memory.total,power.draw"


def sample() -> dict | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        first = out.stdout.strip().splitlines()[0]
        timestamp, util, used, total, power = [
            part.strip() for part in first.split(",")
        ]
        return {
            "ts_wall": time.time(),
            "ts_nvidia": timestamp,
            "gpu_utilization_pct": float(util) if util not in ("", "[N/A]") else None,
            "gpu_memory_used_mib": float(used) if used not in ("", "[N/A]") else None,
            "gpu_memory_total_mib": float(total) if total not in ("", "[N/A]") else None,
            "gpu_power_w": float(power) if power not in ("", "[N/A]") else None,
        }
    except Exception:  # noqa: BLE001 - a single bad sample must not kill the run
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--duration", type=float, default=300.0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.duration
    count = 0
    with args.output.open("w", encoding="utf-8") as handle:
        while time.time() < deadline:
            record = sample()
            if record:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
            time.sleep(args.interval)
    print(json.dumps({"output": str(args.output), "samples": count}))


if __name__ == "__main__":
    main()
