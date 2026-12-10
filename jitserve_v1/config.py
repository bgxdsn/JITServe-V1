from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SLOType(str, Enum):
    """Supported first-version SLO types."""

    DEADLINE = "deadline"
    LATENCY = "latency"


@dataclass
class GMaxConfig:
    """Configuration for the standalone GMAX-style scheduler.

    The defaults are deliberately conservative and CPU-only.  They are not
    tuned from the JITServe paper; tune them with your own RTX 5060 traces.
    """

    enabled: bool = True
    batch_size: int = 8
    window_size: int | None = None
    candidate_window: int | None = None
    cutoff: float = 0.8
    use_candidate_filtering: bool = True
    use_sliding_window: bool = True

    # Heuristic timing model used by RequestAnalyzer.
    decode_time_per_token: float = 0.02
    prefill_tokens_per_second: float = 2000.0
    prefill_fixed_overhead: float = 0.005
    default_output_len: int = 128

    # Avoid division by zero when a request has no explicit SLO pressure.
    min_bandwidth: float = 1e-3
    # "kth" = Priority(r_B), the B-th highest priority (JITServe paper).
    batch_priority_mode: str = "kth"

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0.0 <= self.cutoff <= 1.0:
            raise ValueError("cutoff must be in [0, 1]")
        if self.window_size is None:
            self.window_size = self.batch_size
        self.window_size = min(self.window_size, self.batch_size)
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.candidate_window is None:
            self.candidate_window = max(self.batch_size * 4, 8)
        if self.candidate_window < 1:
            raise ValueError("candidate_window must be >= 1")
        if self.decode_time_per_token <= 0:
            raise ValueError("decode_time_per_token must be > 0")
        if self.prefill_tokens_per_second <= 0:
            raise ValueError("prefill_tokens_per_second must be > 0")
        if self.min_bandwidth <= 0:
            raise ValueError("min_bandwidth must be > 0")
        if self.batch_priority_mode not in {"max", "avg", "kth"}:
            raise ValueError("batch_priority_mode must be 'max', 'avg' or 'kth'")
