from __future__ import annotations

import time

from .config import SLOType
from .models import RequestInfo, RequestSLOState


class SLOTracker:
    """Tracks request-level TTFT, TBT, deadline and SLO outcome.

    All timestamps should come from a monotonic clock.  If a timestamp is
    omitted, ``time.perf_counter`` is used.
    """

    def __init__(self) -> None:
        self._states: dict[str, RequestSLOState] = {}

    @staticmethod
    def _now(timestamp: float | None) -> float:
        return time.perf_counter() if timestamp is None else timestamp

    def on_request_arrival(
        self, request: RequestInfo, timestamp: float | None = None
    ) -> RequestSLOState:
        state = RequestSLOState(
            request_id=request.request_id,
            arrival_time=self._now(timestamp if timestamp is not None else request.arrival_time),
            prompt_len=request.prompt_len,
            deadline=request.deadline,
            slo_type=request.slo_type,
            ttft_slo=request.ttft_slo,
            tbt_slo=request.tbt_slo,
        )
        self._states[request.request_id] = state
        return state

    def on_first_token(
        self, request_id: str, timestamp: float | None = None
    ) -> RequestSLOState:
        state = self._state(request_id)
        ts = self._now(timestamp)
        if state.first_token_time is None:
            state.first_token_time = ts
            state.ttft = ts - state.arrival_time
        state.last_token_time = ts
        return state

    def on_token_generated(
        self, request_id: str, timestamp: float | None = None
    ) -> RequestSLOState:
        state = self._state(request_id)
        ts = self._now(timestamp)
        state.output_token_times.append(ts)
        state.output_tokens += 1
        state.last_token_time = ts

        if state.first_token_time is None:
            state.first_token_time = ts
            state.ttft = ts - state.arrival_time

        intervals = [
            b - a
            for a, b in zip(state.output_token_times, state.output_token_times[1:])
            if b >= a
        ]
        if intervals:
            state.avg_tbt = sum(intervals) / len(intervals)
        return state

    def on_request_finished(
        self,
        request_id: str,
        timestamp: float | None = None,
        output_tokens: int | None = None,
    ) -> RequestSLOState:
        state = self._state(request_id)
        state.finish_time = self._now(timestamp)
        if output_tokens is not None:
            state.output_tokens = output_tokens
        state.slo_met = self.evaluate(request_id)
        return state

    def evaluate(self, request_id: str) -> bool:
        """Evaluate SLO satisfaction.  Call after finish for definitive result."""

        state = self._state(request_id)

        if state.slo_type == SLOType.DEADLINE:
            if state.deadline is None:
                return True
            if state.finish_time is None:
                return state.arrival_time <= state.deadline
            return state.finish_time <= state.deadline

        if state.slo_type == SLOType.LATENCY:
            if state.ttft_slo is not None:
                if state.ttft is None or state.ttft > state.ttft_slo:
                    return False
            if state.tbt_slo is not None and state.avg_tbt is not None:
                if state.avg_tbt > state.tbt_slo:
                    return False
            return True

        return True

    def state(self, request_id: str) -> RequestSLOState:
        return self._state(request_id)

    def states(self) -> dict[str, RequestSLOState]:
        return dict(self._states)

    def _state(self, request_id: str) -> RequestSLOState:
        try:
            return self._states[request_id]
        except KeyError as exc:
            raise KeyError(
                f"unknown request_id={request_id!r}; call on_request_arrival first"
            ) from exc
