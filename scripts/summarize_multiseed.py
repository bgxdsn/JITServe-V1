#!/usr/bin/env python3
"""Aggregate paired FCFS/GMAX multi-seed summaries into mean and range."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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

# Second table: first-token, inter-token and throughput metrics.
LATENCY_RATE_METRICS = [
    ("e2e_ttft_from_target_p50_ms", "E2E TTFT P50 (ms)", 1),
    ("e2e_ttft_from_target_p95_ms", "E2E TTFT P95 (ms)", 1),
    ("response_header_to_first_token_p95_ms", "Resp-header->token P95 (ms)", 1),
    ("server_ttft_p50_ms", "Server TTFT P50 (ms)", 1),
    ("server_ttft_p95_ms", "Server TTFT P95 (ms)", 1),
    ("client_itl_p50_ms", "Client ITL P50 (ms)", 1),
    ("client_itl_p95_ms", "Client ITL P95 (ms)", 1),
    ("server_mean_itl_p50_ms", "Server ITL P50 (ms)", 1),
    ("server_mean_itl_p95_ms", "Server ITL P95 (ms)", 1),
    ("output_tokens_per_s", "Output Tokens/s", 1),
    ("requests_per_s", "Requests/s", 3),
    ("goodput_tokens_per_s", "Goodput Tokens/s", 1),
]

# Nested scheduler-overhead fields (under summary["scheduler_overhead"]).
OVERHEAD_METRICS = [
    ("candidates_p95", "Candidates P95", 1),
    ("reordered_count_p50", "Reordered P50", 1),
    ("reordered_count_p95", "Reordered P95", 1),
    ("overhead_ms_p50", "Overhead P50 (ms)", 4),
    ("overhead_ms_p95", "Overhead P95 (ms)", 4),
    ("overhead_ms_p100", "Overhead Max (ms)", 4),
]


def _nested_values(summaries: dict[int, dict], prefix: str, key: str) -> list[float]:
    values = []
    for summary in summaries.values():
        container = summary
        for part in prefix.split("."):
            container = (container or {}).get(part, {}) if isinstance(container, dict) else {}
        value = (container or {}).get(key) if isinstance(container, dict) else None
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _iso_to_epoch(value) -> float | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return dt.datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def gpu_stats(summary: dict) -> dict:
    """Clip GPU samples to this run's measured window.

    The sample file is next to the summary.  The window is derived from the
    run timestamp (end of the benchmark) minus experiment_duration_s.  If
    either is missing, all samples are used, which is still bounded by the
    collector lifecycle in run_multiseed_pair_wsl.sh.
    """

    directory = summary.get("_dir")
    name = (summary.get("run") or {}).get("gpu_samples_file")
    if not directory or not name:
        return {}
    path = Path(directory) / name
    if not path.is_file():
        return {}

    end = _iso_to_epoch((summary.get("run") or {}).get("timestamp"))
    duration = summary.get("experiment_duration_s")
    start = end - float(duration) if end is not None and duration else None

    util, used, power = [], [], []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = sample.get("ts_wall")
            if start is not None and ts is not None and not (start <= ts <= end + 1):
                continue
            for values, key in (
                (util, "gpu_utilization_pct"),
                (used, "gpu_memory_used_mib"),
                (power, "gpu_power_w"),
            ):
                value = sample.get(key)
                if isinstance(value, (int, float)):
                    values.append(float(value))

    result = {"samples": len(util)}
    if util:
        result.update({
            "util_mean": statistics.fmean(util),
            "util_p95": statistics.quantiles(util, n=20)[-1] if len(util) > 1 else util[0],
            "mem_mean": statistics.fmean(used) if used else None,
            "mem_peak": max(used) if used else None,
            "power_mean": statistics.fmean(power) if power else None,
        })
    return result


def load_summaries(directory: Path, policy: str) -> dict[int, dict]:
    """Return {seed: summary}.  Keyed by seed, never by file order."""

    result: dict[int, dict] = {}
    for path in sorted(directory.glob(f"{policy}_s*_summary.json")):
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["_path"] = path.name
        summary["_dir"] = directory
        seed = (summary.get("run") or {}).get("seed")
        if seed is None:
            raise SystemExit(f"{path.name}: missing run.seed; refusing to aggregate")
        if seed in result:
            raise SystemExit(f"duplicate seed {seed} for {policy}: {result[seed]['_path']} and {path.name}")
        result[seed] = summary
    return result


def _get_path(data: dict, dotted: str):
    """Read a nested field; raise KeyError when any segment is missing."""

    value = data
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(dotted)
        value = value[key]
    return value


# Fields that must be identical for the two policies of the *same* seed.
# A difference means the pair did not run the same model / load / trace.
PAIRED_FIELDS = (
    "environment.model.fingerprint",
    "load",
    "server_args",
    "run.trace_file",
    "run.trace_requests",
)


def _enabled_flag(value) -> int | None:
    """Normalise JITSERVE_ENABLED to 0/1, or None when missing/unknown."""

    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value if value in (0, 1) else None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("0", "false", "off", "no", "disabled"):
            return 0
        if text in ("1", "true", "on", "yes", "enabled"):
            return 1
    return None


def _trace_sha256(summary: dict) -> str | None:
    """Return the trace SHA256: prefer recorded field, else hash the local file."""

    run = summary.get("run") or {}
    recorded = run.get("trace_sha256")
    if recorded:
        return str(recorded)

    trace_name = run.get("trace_file")
    directory = summary.get("_dir")
    if not trace_name or not directory:
        return None
    path = Path(directory) / str(trace_name)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(
    fcfs: dict[int, dict],
    gmax: dict[int, dict],
    check_trace_content: bool = True,
) -> None:
    """Refuse to aggregate unless the paired data is trustworthy."""

    problems: list[str] = []
    if not fcfs:
        problems.append("no fcfs summaries found")
    if not gmax:
        problems.append("no gmax summaries found")

    if fcfs and gmax and set(fcfs) != set(gmax):
        problems.append(
            f"seed sets differ: fcfs={sorted(fcfs)} vs gmax={sorted(gmax)}"
        )

    for policy, group in (("fcfs", fcfs), ("gmax", gmax)):
        for seed, summary in group.items():
            name = summary["_path"]
            validation = summary.get("validation") or {}
            if validation.get("ok") is not True:
                detail = "; ".join(validation.get("problems") or ["missing validation"])
                problems.append(f"{name} (seed {seed}): validation failed ({detail})")
            env = summary.get("environment") or {}
            if not env.get("vllm_git_sha"):
                problems.append(f"{name}: missing environment.vllm_git_sha")
            if not env.get("jitserve_git_sha"):
                problems.append(f"{name}: missing environment.jitserve_git_sha")
            if env.get("vllm_dirty") is not False:
                problems.append(f"{name}: vllm_dirty is not false")
            if env.get("jitserve_dirty") is not False:
                problems.append(f"{name}: jitserve_dirty is not false")

            # Policy name and JITSERVE_ENABLED must agree with the group.
            policy_meta = summary.get("policy") or {}
            expected_flag = 0 if policy == "fcfs" else 1
            actual_name = policy_meta.get("name")
            if actual_name != policy:
                problems.append(
                    f"{name}: policy.name is {actual_name!r}, expected {policy!r}"
                )
            actual_flag = _enabled_flag(policy_meta.get("JITSERVE_ENABLED"))
            if actual_flag != expected_flag:
                problems.append(
                    f"{name}: JITSERVE_ENABLED is {policy_meta.get('JITSERVE_ENABLED')!r}, "
                    f"expected {expected_flag} for {policy}"
                )

    # Per-seed pairing must be exact: same model, load, server args and trace.
    # Seed sets already checked above; iterate the intersection only.
    for seed in sorted(set(fcfs) & set(gmax)):
        for field in PAIRED_FIELDS:
            try:
                f_value = _get_path(fcfs[seed], field)
            except KeyError:
                problems.append(f"seed {seed} fcfs: missing {field}")
                continue
            try:
                g_value = _get_path(gmax[seed], field)
            except KeyError:
                problems.append(f"seed {seed} gmax: missing {field}")
                continue
            if f_value != g_value:
                problems.append(
                    f"seed {seed}: paired {field} differs: "
                    f"fcfs={f_value!r} vs gmax={g_value!r}"
                )

        # The two policies must have consumed byte-identical trace content.
        # Prefer a recorded trace_sha256; otherwise hash the local file.
        if check_trace_content:
            f_sha = _trace_sha256(fcfs[seed])
            g_sha = _trace_sha256(gmax[seed])
            if f_sha is None or g_sha is None:
                problems.append(
                    f"seed {seed}: cannot verify trace content "
                    f"(fcfs_sha={f_sha}, gmax_sha={g_sha}; "
                    "record run.trace_sha256 or keep trace files next to summaries)"
                )
            elif f_sha != g_sha:
                problems.append(
                    f"seed {seed}: trace SHA256 differs between policies: "
                    f"fcfs={f_sha} vs gmax={g_sha}"
                )

    # All summaries must come from the same pair of commits.
    shas = {
        (s.get("environment", {}).get("vllm_git_sha"),
         s.get("environment", {}).get("jitserve_git_sha"))
        for group in (fcfs, gmax) for s in group.values()
    }
    if len(shas) > 1:
        rendered = sorted(str(pair) for pair in shas)
        problems.append(f"inconsistent environment SHAs across summaries: {rendered}")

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

    verify(fcfs, gmax, check_trace_content=True)
    seeds = sorted(set(fcfs) & set(gmax))
    print(f"verification OK: {len(seeds)} paired seeds {seeds}, all validations passed\n")

    lines = [
        "# 多 Seed 配对实验结果",
        "",
        f"配对 seed 数：{len(seeds)}（seed {seeds}；FCFS 与 GMAX 使用同一份 Trace、"
        "相同负载、交替启动顺序）",
        "",
        "| 指标 | FCFS mean [min, max] | GMAX mean [min, max] | 变化 | seed 一致性 |",
        "| --- | --- | --- | --- | --- |",
    ]
    data = {"fcfs": {}, "gmax": {}, "pairs": len(seeds), "seeds": seeds}
    for key, label, digits in METRICS:
        f_values = [fcfs[s][key] for s in seeds if fcfs[s].get(key) is not None]
        g_values = [gmax[s][key] for s in seeds if gmax[s].get(key) is not None]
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
        # Per-seed direction, paired by seed key (never by file order).
        # Throughput-like metrics: higher is better.  Latency-like: lower is.
        higher_is_better = key in ("slo_attainment", "goodput_tokens")
        paired = []
        for seed in seeds:
            fv, gv = fcfs[seed].get(key), gmax[seed].get(key)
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

    # ---- Table 2: first-token / ITL / throughput ----
    lines += [
        "",
        "## 首 Token、逐 Token 延迟与吞吐",
        "",
        "E2E TTFT = 首 Token − Trace 目标到达（含调度+传输+排队+prefill）；"
        "Server TTFT = vLLM 引擎内部 TTFT；Response-header→token 为旧口径，仅作对照。",
        "",
        "| 指标 | FCFS mean [min, max] | GMAX mean [min, max] | 变化 | seed 一致性 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, label, digits in LATENCY_RATE_METRICS:
        f_values = [fcfs[s][key] for s in seeds if fcfs[s].get(key) is not None]
        g_values = [gmax[s][key] for s in seeds if gmax[s].get(key) is not None]
        if not f_values or not g_values:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A |")
            continue
        f_mean, f_min, f_max, _ = stats(f_values)
        g_mean, g_min, g_max, _ = stats(g_values)
        fmt = f"{{:.{digits}f}}"
        data["fcfs"][key] = {"mean": f_mean, "min": f_min, "max": f_max}
        data["gmax"][key] = {"mean": g_mean, "min": g_min, "max": g_max}
        delta = (
            f"{(g_mean / f_mean - 1) * 100:+.1f}%" if f_mean else "N/A"
        )
        higher_is_better = key.endswith("_per_s")
        paired = [
            (fcfs[seed].get(key), gmax[seed].get(key))
            for seed in seeds
            if fcfs[seed].get(key) is not None and gmax[seed].get(key) is not None
        ]
        better = sum(
            1 for fv, gv in paired if (gv > fv if higher_is_better else gv < fv)
        )
        worse = sum(
            1 for fv, gv in paired if (gv < fv if higher_is_better else gv > fv)
        )
        verdict = (
            f"{better}/{len(paired)} seed GMAX 更优"
            if better >= worse
            else f"{worse}/{len(paired)} seed GMAX 更差"
        )
        data.setdefault("per_seed_direction", {})[key] = {
            "gmax_better": better, "gmax_worse": worse, "pairs": len(paired),
            "higher_is_better": higher_is_better,
        }
        lines.append(
            f"| {label} | {fmt.format(f_mean)} [{fmt.format(f_min)}, {fmt.format(f_max)}]"
            f" | {fmt.format(g_mean)} [{fmt.format(g_min)}, {fmt.format(g_max)}]"
            f" | {delta} | {verdict} |"
        )

    # ---- Table 3: GMAX scheduler overhead (FCFS has no reorder events) ----
    lines += [
        "",
        "## GMAX Scheduler Overhead",
        "",
        "候选数 = 参与评分的请求数；重排数 = 实际改变位置的队列槽位数；"
        "Overhead = 单次 WAITING 队列选择的墙钟耗时。FCFS 无重排，故仅列 GMAX。",
        "",
        "| 指标 | GMAX mean [min, max] |",
        "| --- | --- |",
    ]
    for key, label, digits in OVERHEAD_METRICS:
        values = _nested_values(gmax, "scheduler_overhead", key)
        if not values:
            lines.append(f"| {label} | N/A |")
            continue
        mean, low, high, _ = stats(values)
        data.setdefault("gmax_overhead", {})[key] = {
            "mean": mean, "min": low, "max": high, "samples": len(values),
        }
        lines.append(f"| {label} | {mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}] |")

    # ---- Table 4: GPU utilization / memory / power ----
    lines += [
        "",
        "## GPU 资源占用（对齐实验时间窗）",
        "",
        "| 指标 | FCFS mean [min, max] | GMAX mean [min, max] |",
        "| --- | --- | --- |",
    ]
    gpu_data: dict = {}
    for key, label, digits in (
        ("util_mean", "GPU Utilization 均值 (%)", 1),
        ("util_p95", "GPU Utilization P95 (%)", 1),
        ("mem_mean", "GPU Memory 均值 (MiB)", 0),
        ("mem_peak", "GPU Memory Peak (MiB)", 0),
        ("power_mean", "Power 均值 (W)", 1),
    ):
        f_values = [
            gpu_stats(fcfs[s])[key] for s in seeds
            if key in gpu_stats(fcfs[s])
        ]
        g_values = [
            gpu_stats(gmax[s])[key] for s in seeds
            if key in gpu_stats(gmax[s])
        ]
        gpu_data[key] = {"fcfs": f_values, "gmax": g_values}
        def formatted(values):
            if not values:
                return "N/A"
            mean, low, high, _ = stats(values)
            return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"
        lines.append(f"| {label} | {formatted(f_values)} | {formatted(g_values)} |")
    data["gpu"] = gpu_data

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
