from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jitserve_v1 import (  # noqa: E402
    GMaxConfig,
    JITServeSchedulerAdapter,
    RequestInfo,
    SLOType,
)


def main() -> None:
    config = GMaxConfig(
        batch_size=3,
        cutoff=0.8,
        decode_time_per_token=0.02,
        prefill_tokens_per_second=2000.0,
    )
    adapter = JITServeSchedulerAdapter(config)

    requests = [
        RequestInfo("short", 128, output_len_est=64, arrival_time=0.0, deadline=2.0),
        RequestInfo("medium", 512, output_len_est=128, arrival_time=0.1, deadline=4.0),
        RequestInfo("long", 1024, output_len_est=256, arrival_time=0.2, deadline=8.0),
        RequestInfo(
            "tbt",
            256,
            output_len_est=128,
            arrival_time=0.3,
            slo_type=SLOType.LATENCY,
            ttft_slo=0.5,
            tbt_slo=0.05,
        ),
    ]

    for request in requests:
        adapter.on_arrival(request)

    selected = adapter.select_for_schedule(requests, now=1.0)
    analyses = {
        request.request_id: adapter.analyzer.analyze(request, now=1.0).priority
        for request in requests
    }

    # Simulate independent per-request lifecycles so the metrics path is
    # exercised with realistic TTFT/TBT values instead of a shared clock.
    for request in requests:
        token_time = request.arrival_time + 0.1
        adapter.on_first_token(request.request_id, timestamp=token_time)
        output_len = request.output_len_est or config.default_output_len
        for _ in range(output_len):
            token_time += config.decode_time_per_token
            adapter.on_token_generated(request.request_id, timestamp=token_time)
        adapter.on_finished(
            request.request_id,
            timestamp=token_time,
            output_tokens=output_len,
        )

    clock = max(request.arrival_time for request in requests) + 6.0

    print(
        json.dumps(
            {
                "selected_request_ids": [r.request_id for r in selected],
                "selection": adapter.last_selection,
                "priorities": analyses,
                "metrics": adapter.metrics(window_duration=clock),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
