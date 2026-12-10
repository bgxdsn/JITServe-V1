from __future__ import annotations

import math

from .config import GMaxConfig, SLOType
from .models import AnalysisResult, RequestInfo, RequestSLOState


class RequestAnalyzer:
    """Heuristic first-version request analyzer.

    It estimates remaining output length, remaining generation time, required
    service bandwidth, expected goodput and GMAX priority.  It intentionally
    does not include a QRF output-length predictor.
    """

    def __init__(self, config: GMaxConfig | None = None) -> None:
        self.config = config or GMaxConfig()

    def analyze(
        self,
        request: RequestInfo,
        now: float | None = None,
        state: RequestSLOState | None = None,
    ) -> AnalysisResult:
        cfg = self.config
        now = request.arrival_time if now is None else now

        output_est = (
            request.output_len_est
            if request.output_len_est is not None
            else cfg.default_output_len
        )
        if state is not None and state.output_tokens > request.output_tokens_generated:
            request.output_tokens_generated = state.output_tokens

        output_rem = max(output_est - request.output_tokens_generated, 0)

        if request.is_finished() or output_rem == 0:
            return AnalysisResult(
                request_id=request.request_id,
                output_length_est=output_est,
                output_length_rem=0,
                remaining_time=None if request.deadline is None else request.deadline - now,
                estimated_generation_time=0.0,
                required_bandwidth=0.0,
                goodput=0.0,
                priority=0.0,
                feasible=True,
                note="finished_or_no_remaining_output",
            )

        started = request.first_token_time is not None or request.output_tokens_generated > 0
        prefill_time = (
            0.0
            if started
            else request.prompt_len / cfg.prefill_tokens_per_second
            + cfg.prefill_fixed_overhead
        )
        decode_time = cfg.decode_time_per_token
        estimated_generation_time = prefill_time + output_rem * decode_time

        if request.slo_type == SLOType.DEADLINE:
            if request.deadline is None:
                required_bandwidth = 0.0
                feasible = True
                note = "no_deadline"
            else:
                remaining_time = request.deadline - now
                if remaining_time <= 0:
                    required_bandwidth = math.inf
                    feasible = False
                    note = "deadline_already_passed"
                else:
                    required_bandwidth = estimated_generation_time / remaining_time
                    feasible = required_bandwidth <= 1.0
                    note = "deadline"
        elif request.slo_type == SLOType.LATENCY:
            pressures: list[float] = []
            if request.ttft_slo is not None and not started:
                pressures.append(prefill_time / max(request.ttft_slo, 1e-9))
            if request.tbt_slo is not None:
                pressures.append(decode_time / max(request.tbt_slo, 1e-9))
            required_bandwidth = max(pressures, default=0.0)
            feasible = required_bandwidth <= 1.0
            note = "latency"
        else:
            required_bandwidth = 0.0
            feasible = True
            note = "unknown_slo_type"

        goodput = float(output_rem) if feasible else 0.0
        effective_bandwidth = max(required_bandwidth, cfg.min_bandwidth)
        priority = goodput / effective_bandwidth

        remaining_time = (
            None if request.deadline is None else request.deadline - now
        )

        return AnalysisResult(
            request_id=request.request_id,
            output_length_est=output_est,
            output_length_rem=output_rem,
            remaining_time=remaining_time,
            estimated_generation_time=estimated_generation_time,
            required_bandwidth=required_bandwidth,
            goodput=goodput,
            priority=priority,
            feasible=feasible,
            note=note,
        )

    def calculate_priority(
        self,
        request: RequestInfo,
        now: float | None = None,
        state: RequestSLOState | None = None,
    ) -> float:
        """Convenience wrapper for tests and ablation experiments."""

        return self.analyze(request, now=now, state=state).priority
