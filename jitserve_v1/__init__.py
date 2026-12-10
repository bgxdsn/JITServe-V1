"""JITServe-V1: standalone SLO-aware scheduling modules for vLLM V1 adaptation.

This package implements the CPU-side parts of the JITServe idea: request
analysis, SLO tracking, GMAX-style candidate filtering and grouped batch
selection.  It deliberately does not contain a GPU inference engine.  See
``docs/scheduler_integration.md`` for how to hook these modules into vLLM V1.
"""

from .config import GMaxConfig, SLOType
from .models import RequestInfo, RequestSLOState, AnalysisResult, ScoredRequest
from .request_analyzer import RequestAnalyzer
from .slo_tracker import SLOTracker
from .gmax_policy import GMaxPolicy
from .metrics import compute_metrics, percentile
from .scheduler_adapter import JITServeSchedulerAdapter

__all__ = [
    "GMaxConfig",
    "SLOType",
    "RequestInfo",
    "RequestSLOState",
    "AnalysisResult",
    "ScoredRequest",
    "RequestAnalyzer",
    "SLOTracker",
    "GMaxPolicy",
    "compute_metrics",
    "percentile",
    "JITServeSchedulerAdapter",
]
