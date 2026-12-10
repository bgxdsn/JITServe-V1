#!/usr/bin/env python3
"""Generate dependency-free SVG charts from metrics JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar_chart(
    title: str,
    series: list[tuple[str, float]],
    width: int = 640,
    height: int = 320,
    ylabel: str = "",
) -> str:
    margin_left, margin_right = 70, 20
    margin_top, margin_bottom = 50, 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    max_value = max((value for _, value in series), default=1.0) or 1.0
    max_value *= 1.15

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="18" font-family="sans-serif" fill="#1f2937">{esc(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - margin_right}" y2="{margin_top + plot_h}" stroke="#9ca3af"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#9ca3af"/>',
    ]
    if ylabel:
        parts.append(
            f'<text x="{margin_left}" y="{margin_top - 12}" font-size="12" font-family="sans-serif" fill="#6b7280">{esc(ylabel)}</text>'
        )

    slot = plot_w / max(len(series), 1)
    bar_w = slot * 0.55
    palette = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b"]
    for index, (label, value) in enumerate(series):
        x = margin_left + index * slot + (slot - bar_w) / 2
        bar_h = (value / max_value) * plot_h
        y = margin_top + plot_h - bar_h
        color = palette[index % len(palette)]
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}" rx="4"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12" font-family="sans-serif" fill="#374151">{value:.2f}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{margin_top + plot_h + 22:.1f}" text-anchor="middle" font-size="12" font-family="sans-serif" fill="#374151">{esc(label)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def load_metrics(prefix: Path, policy: str) -> list[dict]:
    result = []
    for path in sorted(prefix.glob(f"{policy}_*metrics.json")):
        with path.open("r", encoding="utf-8") as handle:
            result.append(json.load(handle))
    return result


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="directory containing metrics JSON")
    parser.add_argument("--output", type=Path, default=Path("charts"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    fcfs = load_metrics(args.directory, "fcfs")
    gmax = load_metrics(args.directory, "gmax")

    if not fcfs or not gmax:
        raise SystemExit("need both fcfs_*metrics.json and gmax_*metrics.json")

    charts = {
        "goodput": bar_chart(
            "Goodput (tokens, mean over repeats)",
            [("FCFS", mean([m["goodput_tokens"] for m in fcfs])),
             ("GMAX", mean([m["goodput_tokens"] for m in gmax]))],
            ylabel="tokens",
        ),
        "slo_attainment": bar_chart(
            "SLO Attainment (mean over repeats)",
            [("FCFS", mean([m["slo_attainment"] for m in fcfs])),
             ("GMAX", mean([m["slo_attainment"] for m in gmax]))],
            ylabel="ratio",
        ),
        "ttft_p50": bar_chart(
            "TTFT P50 (ms, mean over repeats)",
            [("FCFS", mean([m["ttft_p50_ms"] for m in fcfs])),
             ("GMAX", mean([m["ttft_p50_ms"] for m in gmax]))],
            ylabel="ms",
        ),
    }

    ablation_dir = args.directory.parent / "ablation"
    main_dir = args.directory.parent
    if ablation_dir.exists():
        def metric_from(path: Path) -> dict | None:
            if not path.exists():
                return None
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)

        candidates = [
            ("FCFS", metric_from(main_dir / "fcfs_r2.0_metrics.json")),
            ("Priority", metric_from(ablation_dir / "priority_only_s1_metrics.json")),
            ("GMAX", metric_from(main_dir / "gmax_r2.0_metrics.json")),
            ("NoFilter", metric_from(ablation_dir / "gmax_no_filter_s1_metrics.json")),
        ]
        variants = [(name, m["goodput_tokens"]) for name, m in candidates if m]
        if variants:
            charts["ablation_goodput"] = bar_chart(
                "Ablation: Goodput by variant (seed=1)",
                variants,
                ylabel="tokens",
            )

    for name, svg in charts.items():
        path = args.output / f"{name}.svg"
        path.write_text(svg, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
