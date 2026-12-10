#!/usr/bin/env python3
"""Aggregate repeated experiment metrics into mean +/- std tables."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

FIELDS = [
    ("slo_attainment", "SLO 达成率", 4),
    ("goodput_tokens", "Goodput (tokens)", 1),
    ("goodput_tokens_per_s", "Goodput (tok/s)", 2),
    ("output_tokens_per_s", "Throughput (tok/s)", 2),
    ("ttft_p50_ms", "TTFT P50 (ms)", 1),
    ("ttft_p95_ms", "TTFT P95 (ms)", 1),
    ("e2e_p95_ms", "E2E P95 (ms)", 1),
]


def load(prefix: Path, policy: str) -> list[dict]:
    files = sorted(prefix.glob(f"{policy}_*metrics.json"))
    result = []
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            result.append(json.load(handle))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policies", nargs="+", default=["fcfs", "gmax"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    datasets = {policy: load(args.directory, policy) for policy in args.policies}
    lines = [
        "# 多组重复实验统计",
        "",
        "每组为 40 个 Poisson 请求（λ=2.0），seed 2/3/4，相同硬件与 SLO 配置。",
        "",
        "| 指标 | " + " | ".join(f"{p} (n={len(d)})" for p, d in datasets.items()) + " |",
        "| --- | " + " | ".join("---" for _ in datasets) + " |",
    ]
    for key, label, digits in FIELDS:
        cells = []
        for policy in args.policies:
            values = [item[key] for item in datasets[policy] if key in item]
            if not values:
                cells.append("N/A")
                continue
            mean = statistics.fmean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            fmt = f"{{:.{digits}f}}"
            cells.append(f"{fmt.format(mean)} ± {fmt.format(std)}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    if "fcfs" in datasets and "gmax" in datasets and datasets["fcfs"] and datasets["gmax"]:
        f = statistics.fmean([x["goodput_tokens"] for x in datasets["fcfs"]])
        g = statistics.fmean([x["goodput_tokens"] for x in datasets["gmax"]])
        fa = statistics.fmean([x["slo_attainment"] for x in datasets["fcfs"]])
        ga = statistics.fmean([x["slo_attainment"] for x in datasets["gmax"]])
        lines += [
            "",
            "## 统计结论",
            "",
            f"- Goodput 均值：FCFS {f:.0f} → GMAX {g:.0f}（{(g/f - 1) * 100:+.1f}%）",
            f"- SLO 达成率均值：FCFS {fa:.3f} → GMAX {ga:.3f}（{(ga - fa) * 100:+.1f} 个百分点）",
        ]

    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
