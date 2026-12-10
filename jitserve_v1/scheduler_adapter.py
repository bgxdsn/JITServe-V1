from __future__ import annotations

import time

from .config import GMaxConfig
from .gmax_policy import GMaxPolicy
from .metrics import compute_metrics
from .models import RequestInfo
from .request_analyzer import RequestAnalyzer
from .slo_tracker import SLOTracker


class JITServeSchedulerAdapter:
    """CPU-side adapter that mimics the scheduler hook points.

    This class does not execute model inference.  It shows the lifecycle and
    records selection overhead.  A real vLLM V1 integration should call
    ``select_for_schedule`` from the native scheduling loop while leaving
    KV-cache allocation, token budget and preemption to vLLM.
    """

    def __init__(self, config: GMaxConfig | None = None) -> None:
        self.config = config or GMaxConfig()
        self.tracker = SLOTracker()
        self.analyzer = RequestAnalyzer(self.config)
        self.policy = GMaxPolicy(self.config, self.analyzer)
        self.last_selection: dict[str, object] = {}

    def on_arrival(
        self, request: RequestInfo, timestamp: float | None = None
    ) -> None:
        self.tracker.on_request_arrival(request, timestamp=timestamp)

    def on_first_token(
        self, request_id: str, timestamp: float | None = None
    ) -> None:
        self.tracker.on_first_token(request_id, timestamp=timestamp)

    def on_token_generated(
        self, request_id: str, timestamp: float | None = None
    ) -> None:
        self.tracker.on_token_generated(request_id, timestamp=timestamp)

    def on_finished(
        self,
        request_id: str,
        timestamp: float | None = None,
        output_tokens: int | None = None,
    ) -> None:
        self.tracker.on_request_finished(
            request_id, timestamp=timestamp, output_tokens=output_tokens
        )

    def select_for_schedule(
        self,
        waiting_requests: list[RequestInfo],
        now: float | None = None,
    ) -> list[RequestInfo]:
        start = time.perf_counter()
        selected = self.policy.select_candidates(
            waiting_requests,
            now=now,
            states=self.tracker.states(),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.last_selection = {
            "candidate_count": len(waiting_requests),
            "selected_count": len(selected),
            "selected_request_ids": [request.request_id for request in selected],
            "selection_overhead_ms": elapsed_ms,
        }
        return selected

    def metrics(self, window_duration: float | None = None) -> dict[str, object]:
        return compute_metrics(self.tracker.states(), window_duration=window_duration)
