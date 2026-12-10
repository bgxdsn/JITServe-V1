#!/usr/bin/env python3
"""Aggregate paired FCFS/GMAX multi-seed summaries into mean and range."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

METRICS = [
    ("slo_attainment", "SLO 达成率", 4),
    ("goodput_tokens", "Goodput (tokens)", 0),
    ("server_queue_time_p50_ms", "Server Queue P50 (ms)", 1),
    ("server_queue_time_p95_ms", "Server Queue P95 (ms)", 1),
    ("e2e_from_target_p95_ms", "E2E P95 (ms)", 1),
]


def load_summaries(directory: Path, policy: str) -> list[dict]:
    result = []
    for path in sorted(directory.glob(f"{policy}_s*_summary.json")):
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["_path"] = path.name
        result.append(summary)
    return result


def verify(summaries: dict[str, list[dict]]) -> None:
    """Refuse to aggregate unless the paired data is trustworthy."""

    problems: list[str] = []
    seed_sets: dict[str, set[int]] = {}

    for policy, items in summaries.items():
        if not items:
            problems.append(f"no summaries found for {policy}")
            continue
        seeds = set()
        for summary in items:
            name = summary["_path"]
            run = summary.get("run", {})
            seed = run.get("seed")
            if seed is None:
                problems.append(f"{name}: missing run.seed")
                continue
            seeds.add(seed)
            validation = summary.get("validation") or {}
            if validation.get("ok") is not True:
                detail = "; ".join(validation.get("problems") or ["missing validation"])
                problems.append(f"{name}: validation failed ({detail})")
            if not summary.get("environment", {}).get("vllm_git_sha"):
                problems.append(f"{name}: missing environment.vllm_git_sha")
            if not summary.get("environment", {}).get("jitserve_git_sha"):
                problems.append(f"{name}: missing environment.jitserve_git_sha")
        seed_sets[policy] = seeds

    if len(seed_sets) == 2:
        fcfs_seeds = seed_sets.get("fcfs", set())
        gmax_seeds = seed_sets.get("gmax", set())
        if fcfs_seeds != gmax_seeds:
            problems.append(
                "seed sets differ: "
                f"fcfs={sorted(fcfs_seeds)} vs gmax={sorted(gmax_seeds)}"
            )

    if problems:
        raise SystemExit("multiseed verification failed:\n  - " + "\n  - ".join(problems))


def stats(values: list[float]) -> tuple[float, float, float, float]:
    return (
        statistics.fmean(values),
        min(values),
        max(values),
        statistics.stdev(values) if len(values) > 1 else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    fcfs = load_summaries(args.directory, "fcfs")
    gmax = load_summaries(args.directory, "gmax")
    if not fcfs or not gmax:
        raise SystemExit("need both fcfs_s*_summary.json and gmax_s*_summary.json")

    verify({"fcfs": fcfs, "gmax": gmax})
    print(f"verification OK: {len(fcfs)} paired seeds, all validations passed\n")

    lines = [
        "# 多 Seed 配对实验结果",
        "",
        f"配对 seed 数：{len(fcfs)}（FCFS 与 GMAX 使用同一份 Trace、相同负载、交替启动顺序）",
        "",
        "| 指标 | FCFS mean [min, max] | GMAX mean [min, max] | 变化 | seed 一致性 |",
        "| --- | --- | --- | --- | --- |",
    ]
    data = {"fcfs": {}, "gmax": {}, "pairs": len(fcfs)}
    for key, label, digits in METRICS:
        f_values = [m[key] for m in fcfs if m.get(key) is not None]
        g_values = [m[key] for m in gmax if m.get(key) is not None]
        if not f_values or not g_values:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A |")
            continue
        f_mean, f_min, f_max, f_std = stats(f_values)
        g_mean, g_min, g_max, g_std = stats(g_values)
        fmt = f"{{:.{digits}f}}"
        data["fcfs"][key] = {"mean": f_mean, "min": f_min, "max": f_max, "std": f_std}
        data["gmax"][key] = {"mean": g_mean, "min": g_min, "max": g_max, "std": g_std}
        if key == "slo_attainment":
            delta = f"{(g_mean - f_mean) * 100:+.1f} pp"
        else:
            delta = f"{(g_mean / f_mean - 1) * 100:+.1f}%" if f_mean else "N/A"
        # Per-seed direction, so a mean driven by one outlier is visible.
        # Throughput-like metrics: higher is better.  Latency-like: lower is.
        higher_is_better = key in ("slo_attainment", "goodput_tokens")
        paired = []
        for f_item, g_item in zip(fcfs, gmax):
            fv, gv = f_item.get(key), g_item.get(key)
            if fv is None or gv is None:
                continue
            paired.append((fv, gv))
        if higher_is_better:
            better = sum(1 for fv, gv in paired if gv > fv)
            worse = sum(1 for fv, gv in paired if gv < fv)
        else:
            better = sum(1 for fv, gv in paired if gv < fv)
            worse = sum(1 for fv, gv in paired if gv > fv)
        if better >= worse:
            verdict = f"{better}/{len(paired)} seed GMAX 更优"
        else:
            verdict = f"{worse}/{len(paired)} seed GMAX 更差"
        data.setdefault("per_seed_direction", {})[key] = {
            "gmax_better": better,
            "gmax_worse": worse,
            "pairs": len(paired),
            "higher_is_better": higher_is_better,
        }
        lines.append(
            f"| {label} | {fmt.format(f_mean)} [{fmt.format(f_min)}, {fmt.format(f_max)}]"
            f" | {fmt.format(g_mean)} [{fmt.format(g_min)}, {fmt.format(g_max)}] | {delta} | {verdict} |"
        )

    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        (args.output.with_suffix(".json")).write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(text)


if __name__ == "__main__":
    main()
