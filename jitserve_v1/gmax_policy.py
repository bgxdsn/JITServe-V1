from __future__ import annotations

import math

from .config import GMaxConfig
from .models import RequestInfo, RequestSLOState, ScoredRequest
from .request_analyzer import RequestAnalyzer


class GMaxPolicy:
    """GMAX-style candidate filtering and grouped batch selection.

    Workflow:
      1. score every waiting request;
      2. filter candidates with priority >= cutoff * batch_priority;
      3. sort candidates by prompt length and slide a window;
      4. choose the window with the highest summed priority.
    """

    def __init__(
        self,
        config: GMaxConfig | None = None,
        analyzer: RequestAnalyzer | None = None,
    ) -> None:
        self.config = config or GMaxConfig()
        self.analyzer = analyzer or RequestAnalyzer(self.config)

    def score(
        self,
        requests: list[RequestInfo],
        now: float | None = None,
        states: dict[str, RequestSLOState] | None = None,
    ) -> list[ScoredRequest]:
        scored: list[ScoredRequest] = []
        states = states or {}
        for request in requests:
            if request.is_finished():
                continue
            analysis = self.analyzer.analyze(
                request, now=now, state=states.get(request.request_id)
            )
            if analysis.priority <= 0.0:
                continue
            scored.append(
                ScoredRequest(request=request, analysis=analysis, priority=analysis.priority)
            )
        return scored

    def batch_priority(self, scored: list[ScoredRequest]) -> float:
        """Batch priority BP used by candidate filtering.

        Paper definition: BP = Priority(r_B), the B-th highest priority in the
        queue (smaller of max / kth when fewer than B requests are present).
        ``max`` and ``avg`` are kept as ablation modes.
        """

        if not scored:
            return 0.0
        if self.config.batch_priority_mode == "max":
            return max(item.priority for item in scored)
        if self.config.batch_priority_mode == "avg":
            return sum(item.priority for item in scored) / len(scored)
        priorities = sorted((item.priority for item in scored), reverse=True)
        index = min(self.config.batch_size, len(priorities)) - 1
        return priorities[index]

    def filter_candidates(self, scored: list[ScoredRequest]) -> list[ScoredRequest]:
        if not scored or not self.config.use_candidate_filtering:
            return list(scored)
        bp = self.batch_priority(scored)
        if bp <= 0.0 or math.isinf(bp):
            return []
        threshold = self.config.cutoff * bp
        return [item for item in scored if item.priority >= threshold]

    @staticmethod
    def _prompt_variance(window: list[ScoredRequest]) -> float:
        if not window:
            return 0.0
        lengths = [float(item.request.prompt_len) for item in window]
        mean = sum(lengths) / len(lengths)
        return sum((length - mean) ** 2 for length in lengths) / len(lengths)

    def _sliding_windows(
        self, scored: list[ScoredRequest], window_size: int
    ) -> list[list[ScoredRequest]]:
        ordered = sorted(scored, key=lambda item: (item.request.prompt_len, item.request.request_id))
        if len(ordered) <= window_size:
            return [ordered]
        return [ordered[i : i + window_size] for i in range(len(ordered) - window_size + 1)]

    def select_scored_batch(
        self, scored: list[ScoredRequest]
    ) -> list[ScoredRequest]:
        if not scored:
            return []

        if not self.config.use_sliding_window:
            top = sorted(
                scored,
                key=lambda item: (
                    -item.priority,
                    item.request.prompt_len,
                    item.request.request_id,
                ),
            )[: self.config.batch_size]
            return top

        windows = self._sliding_windows(scored, self.config.window_size or self.config.batch_size)
        best = max(
            windows,
            key=lambda window: (
                sum(item.priority for item in window),
                -self._prompt_variance(window),
                -sum(item.request.prompt_len for item in window),
            ),
        )
        return best

    def select_candidates(
        self,
        requests: list[RequestInfo],
        now: float | None = None,
        states: dict[str, RequestSLOState] | None = None,
    ) -> list[RequestInfo]:
        """Return requests GMAX suggests for the next scheduling round."""

        if not self.config.enabled:
            return list(requests[: self.config.batch_size])
        scored = self.score(requests, now=now, states=states)
        candidates = self.filter_candidates(scored)
        return [item.request for item in self.select_scored_batch(candidates)]
