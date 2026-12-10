from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from .models import RequestSLOState


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile.  ``q`` is in [0, 1]."""

    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    weight = pos - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def compute_metrics(
    states: Iterable[RequestSLOState] | dict[str, RequestSLOState],
    window_duration: float | None = None,
) -> dict[str, object]:
    """Compute goodput and latency metrics from tracked request states."""

    if isinstance(states, dict):
        all_states = list(states.values())
    else:
        all_states = list(states)

    finished = [state for state in all_states if state.finish_time is not None]
    met = [state for state in finished if state.slo_met]

    goodput_tokens = sum(state.output_tokens for state in met)
    total_tokens = sum(state.output_tokens for state in finished)
    attainment = (len(met) / len(finished)) if finished else 0.0

    ttfts = [state.ttft for state in finished if state.ttft is not None]
    end_to_end = [
        state.end_to_end_latency
        for state in finished
        if state.end_to_end_latency is not None
    ]
    tbt_intervals = [
        b - a
        for state in finished
        for a, b in zip(state.output_token_times, state.output_token_times[1:])
        if b >= a
    ]

    if window_duration is not None and window_duration > 0:
        duration = window_duration
    elif finished:
        starts = [state.arrival_time for state in all_states]
        ends = [state.finish_time for state in finished if state.finish_time is not None]
        duration = max(ends) - min(starts) if ends and starts else 1.0
    else:
        duration = 1.0
    if duration <= 0:
        duration = 1.0

    return {
        "finished_requests": len(finished),
        "slo_met_requests": len(met),
        "slo_attainment": attainment,
        "goodput_tokens": goodput_tokens,
        "total_output_tokens": total_tokens,
        "output_throughput_tokens_per_s": total_tokens / duration,
        "goodput_tokens_per_s": goodput_tokens / duration,
        "ttft_p50_ms": (percentile(ttfts, 0.50) or 0.0) * 1000.0,
        "ttft_p95_ms": (percentile(ttfts, 0.95) or 0.0) * 1000.0,
        "tbt_p50_ms": (percentile(tbt_intervals, 0.50) or 0.0) * 1000.0,
        "tbt_p95_ms": (percentile(tbt_intervals, 0.95) or 0.0) * 1000.0,
        "e2e_p95_ms": (percentile(end_to_end, 0.95) or 0.0) * 1000.0,
        "e2e_p99_ms": (percentile(end_to_end, 0.99) or 0.0) * 1000.0,
    }
