from __future__ import annotations

from dataclasses import dataclass, field

from .config import SLOType


@dataclass
class RequestInfo:
    """Minimal request view required by the scheduler modules.

    In a real vLLM integration, fill these fields from the engine request and
    use a monotonic clock for all timestamps.
    """

    request_id: str
    prompt_len: int
    output_len_est: int | None = None
    arrival_time: float = 0.0
    deadline: float | None = None
    slo_type: SLOType = SLOType.DEADLINE
    ttft_slo: float | None = None
    tbt_slo: float | None = None
    output_tokens_generated: int = 0
    first_token_time: float | None = None
    finish_time: float | None = None
    last_token_time: float | None = None
    output_token_times: list[float] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prompt_len < 0:
            raise ValueError("prompt_len must be >= 0")
        if self.output_len_est is not None and self.output_len_est < 0:
            raise ValueError("output_len_est must be >= 0")
        if self.output_tokens_generated < 0:
            raise ValueError("output_tokens_generated must be >= 0")

    def is_finished(self) -> bool:
        if self.finish_time is not None:
            return True
        return (
            self.output_len_est is not None
            and self.output_tokens_generated >= self.output_len_est
        )


@dataclass
class RequestSLOState:
    """Logical SLO state tracked by :class:`SLOTracker`."""

    request_id: str
    arrival_time: float
    prompt_len: int = 0
    deadline: float | None = None
    slo_type: SLOType = SLOType.DEADLINE
    ttft_slo: float | None = None
    tbt_slo: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    output_tokens: int = 0
    last_token_time: float | None = None
    ttft: float | None = None
    avg_tbt: float | None = None
    slo_met: bool = False
    output_token_times: list[float] = field(default_factory=list)

    @property
    def end_to_end_latency(self) -> float | None:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time


@dataclass
class AnalysisResult:
    """Output of :class:`RequestAnalyzer`."""

    request_id: str
    output_length_est: int
    output_length_rem: int
    remaining_time: float | None
    estimated_generation_time: float
    required_bandwidth: float
    goodput: float
    priority: float
    feasible: bool
    note: str = ""


@dataclass
class ScoredRequest:
    """A request annotated with analyzer output and GMAX priority."""

    request: RequestInfo
    analysis: AnalysisResult
    priority: float
