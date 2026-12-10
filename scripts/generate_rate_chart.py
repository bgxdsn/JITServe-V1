#!/usr/bin/env python3
"""Generate a dependency-free SVG comparing FCFS vs GMAX across arrival rates."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/jhb/vllm-opt/bench-results/jitserve")


def load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def svg(groups: list[tuple[str, float, float]], title: str, ylabel: str,
        width: int = 680, height: int = 340) -> str:
    ml, mr, mt, mb = 70, 20, 45, 70
    pw, ph = width - ml - mr, height - mt - mb
    maximum = max(max(v1, v2) for _, v1, v2 in groups) * 1.2 or 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="17" font-family="sans-serif" fill="#1f2937">{title}</text>',
        f'<text x="{ml}" y="{mt-10}" font-size="12" font-family="sans-serif" fill="#6b7280">{ylabel}</text>',
        f'<line x1="{ml}" y1="{mt+ph}" x2="{width-mr}" y2="{mt+ph}" stroke="#9ca3af"/>',
    ]
    slot = pw / len(groups)
    for i, (label, v1, v2) in enumerate(groups):
        cx = ml + i * slot + slot / 2
        bw = 26
        for j, (value, color, name) in enumerate([(v1, "#3b82f6", "FCFS"), (v2, "#ef4444", "GMAX")]):
            x = cx - bw - 4 + j * (bw + 8)
            h = value / maximum * ph
            y = mt + ph - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{h:.1f}" fill="{color}" rx="3"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="11" font-family="sans-serif" fill="#374151">{value:.2f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+20:.1f}" text-anchor="middle" font-size="12" font-family="sans-serif" fill="#374151">{label}</text>')
    parts += [
        f'<rect x="{ml}" y="{height-24}" width="12" height="12" fill="#3b82f6"/>',
        f'<text x="{ml+18}" y="{height-14}" font-size="11" font-family="sans-serif" fill="#374151">FCFS</text>',
        f'<rect x="{ml+70}" y="{height-24}" width="12" height="12" fill="#ef4444"/>',
        f'<text x="{ml+88}" y="{height-14}" font-size="11" font-family="sans-serif" fill="#374151">GMAX</text>',
        "</svg>",
    ]
    return "\n".join(parts)


def main() -> None:
    f1 = load(ROOT / "fcfs_r1.0_metrics.json")
    g1 = load(ROOT / "gmax_r1.0_metrics.json")
    f2 = load(ROOT / "fcfs_r2.0_metrics.json")
    g2 = load(ROOT / "gmax_r2.0_metrics.json")

    charts = {
        "rate_goodput": svg(
            [("λ=1.0", f1["goodput_tokens"], g1["goodput_tokens"]),
             ("λ=2.0", f2["goodput_tokens"], g2["goodput_tokens"])],
            "Goodput across arrival rates", "tokens",
        ),
        "rate_slo": svg(
            [("λ=1.0", f1["slo_attainment"], g1["slo_attainment"]),
             ("λ=2.0", f2["slo_attainment"], g2["slo_attainment"])],
            "SLO attainment across arrival rates", "ratio",
        ),
        "rate_e2e_p95": svg(
            [("λ=1.0", f1["e2e_p95_ms"], g1["e2e_p95_ms"]),
             ("λ=2.0", f2["e2e_p95_ms"], g2["e2e_p95_ms"])],
            "E2E P95 latency across arrival rates", "ms",
        ),
    }
    out = ROOT / "charts"
    out.mkdir(exist_ok=True)
    for name, content in charts.items():
        (out / f"{name}.svg").write_text(content, encoding="utf-8")
        print(out / f"{name}.svg")


if __name__ == "__main__":
    main()
