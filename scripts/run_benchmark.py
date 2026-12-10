from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jitserve_v1 import GMaxConfig, JITServeSchedulerAdapter, RequestInfo, SLOType  # noqa: E402

KNOWN_FIELDS = {
    "batch_size",
    "cutoff",
    "use_candidate_filtering",
    "use_sliding_window",
    "decode_time_per_token",
    "prefill_tokens_per_second",
    "prefill_fixed_overhead",
    "default_output_len",
}


def load_config(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_configs(raw: dict[str, object]) -> dict[str, GMaxConfig]:
    base = {key: raw[key] for key in KNOWN_FIELDS if key in raw}

    def build(**overrides: object) -> GMaxConfig:
        values = dict(base)
        values.update(overrides)
        return GMaxConfig(**values)

    return {
        "fcfs": build(enabled=False),
        "priority_only": build(enabled=True, use_sliding_window=False),
        "gmax_no_filter": build(enabled=True, use_candidate_filtering=False),
        "gmax_no_window": build(enabled=True, use_sliding_window=False),
        "gmax": build(enabled=True),
    }


def load_requests(path: Path) -> list[RequestInfo]:
    requests: list[RequestInfo] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            requests.append(
                RequestInfo(
                    request_id=record["request_id"],
                    prompt_len=record["prompt_len"],
                    output_len_est=record.get("output_len_est"),
                    arrival_time=record.get("arrival_time", 0.0),
                    deadline=record.get("deadline"),
                    slo_type=SLOType(record.get("slo_type", "deadline")),
                    ttft_slo=record.get("ttft_slo"),
                    tbt_slo=record.get("tbt_slo"),
                )
            )
    return requests


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-side scheduler microbenchmark.")
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/default.json"))
    parser.add_argument("--trace", type=Path, default=Path("experiments/traces/synthetic_example.jsonl"))
    parser.add_argument("--now", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/selection_benchmark.jsonl"))
    args = parser.parse_args()

    raw = load_config(args.config)
    requests = load_requests(args.trace)
    configs = make_configs(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for name, config in configs.items():
            adapter = JITServeSchedulerAdapter(config)
            for request in requests:
                adapter.on_arrival(request)

            start = time.perf_counter()
            selected = adapter.select_for_schedule(requests, now=args.now)
            wall_ms = (time.perf_counter() - start) * 1000.0

            record = {
                "policy": name,
                "candidate_count": len(requests),
                "selected_count": len(selected),
                "selected_request_ids": [request.request_id for request in selected],
                "selection_overhead_ms": adapter.last_selection["selection_overhead_ms"],
                "wall_time_ms": wall_ms,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))

    print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
