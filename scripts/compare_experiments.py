#!/usr/bin/env python3
"""Compare metrics JSON files and produce a Markdown comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = [
    ("slo_attainment", "SLO 达成率", "{:.3f}"),
    ("goodput_tokens", "Goodput (tokens)", "{:.0f}"),
    ("goodput_tokens_per_s", "Goodput (tok/s)", "{:.2f}"),
    ("output_tokens_per_s", "Throughput (tok/s)", "{:.2f}"),
    ("ttft_p50_ms", "TTFT P50 (ms)", "{:.1f}"),
    ("ttft_p95_ms", "TTFT P95 (ms)", "{:.1f}"),
    ("ttft_p99_ms", "TTFT P99 (ms)", "{:.1f}"),
    ("tbt_p50_ms", "TBT P50 (ms)", "{:.1f}"),
    ("tbt_p95_ms", "TBT P95 (ms)", "{:.1f}"),
    ("e2e_p95_ms", "E2E P95 (ms)", "{:.1f}"),
    ("e2e_p99_ms", "E2E P99 (ms)", "{:.1f}"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path, help="metrics JSON files")
    parser.add_argument("--output", type=Path, default=Path("comparison.md"))
    args = parser.parse_args()

    data = []
    for path in args.inputs:
        with path.open("r", encoding="utf-8") as handle:
            data.append(json.load(handle))

    lines = [
        "# FCFS vs GMAX 实验结果对比",
        "",
        "| 指标 | " + " | ".join(item.get("policy", path.stem) for item, path in zip(data, args.inputs)) + " |",
        "| --- | " + " | ".join("---" for _ in data) + " |",
    ]
    for key, label, fmt in FIELDS:
        values = []
        for item in data:
            value = item.get(key)
            values.append(fmt.format(value) if isinstance(value, (int, float)) else "N/A")
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    if len(data) >= 2:
        baseline, target = data[0], data[1]
        g_goodput = (
            (target["goodput_tokens"] / baseline["goodput_tokens"] - 1) * 100
            if baseline.get("goodput_tokens") else 0.0
        )
        g_attain = (
            (target["slo_attainment"] - baseline["slo_attainment"]) * 100
        )
        lines += [
            "",
            "## 关键结论",
            "",
            f"- Goodput 变化：{g_goodput:+.1f}%",
            f"- SLO 达成率变化：{g_attain:+.1f} 个百分点",
            "",
            "> 注：数据来自 RTX 5060 8GB + Qwen3-0.6B 的真实推理；不同策略使用相同负载、SLO 与硬件配置。",
        ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
