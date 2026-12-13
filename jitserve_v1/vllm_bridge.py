"""Bridge between standalone JITServe modules and vLLM V1 scheduler objects.

This module uses duck typing so it can be imported on Windows (without vLLM)
and inside the vLLM source tree.  It never imports vLLM at module load time.
"""

from __future__ import annotations

import itertools
import logging
import time
from typing import Any

logger = logging.getLogger("vllm.jitserve")

from .config import GMaxConfig, SLOType
from .gmax_policy import GMaxPolicy
from .models import RequestInfo
from .scheduler_adapter import JITServeSchedulerAdapter

DEFAULT_DEADLINE_SLACK = 2.0
DEFAULT_OUTPUT_LEN = 128


def get_slo_metadata(request: Any) -> dict[str, Any]:
    """Read optional SLO metadata attached to a vLLM Request.

    Benchmark clients or an API-server middleware can attach a dict to
    ``request.jitserve_slo``, e.g.::

        {"slo_type": "deadline", "deadline": 123.4}
        {"slo_type": "latency", "ttft_slo": 0.5, "tbt_slo": 0.05}

    If absent, a heuristic deadline is generated so the integration can be
    smoke-tested without changing the API server.
    """

    metadata = getattr(request, "jitserve_slo", None)
    return dict(metadata) if isinstance(metadata, dict) else {}


def request_to_info(request: Any, now: float) -> RequestInfo:
    """Convert a vLLM V1 Request into the standalone RequestInfo view."""

    prompt_ids = getattr(request, "prompt_token_ids", None)
    prompt_len = len(prompt_ids) if prompt_ids is not None else 0

    sampling_params = getattr(request, "sampling_params", None)
    max_tokens = getattr(sampling_params, "max_tokens", None) if sampling_params else None
    output_est = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else DEFAULT_OUTPUT_LEN

    output_token_ids = getattr(request, "output_token_ids", None)
    generated = len(output_token_ids) if output_token_ids is not None else 0

    metadata = get_slo_metadata(request)
    slo_type_value = metadata.get("slo_type", "deadline")
    try:
        slo_type = SLOType(slo_type_value)
    except ValueError:
        slo_type = SLOType.DEADLINE

    deadline = metadata.get("deadline")
    if deadline is None and slo_type == SLOType.DEADLINE:
        deadline = (
            now
            + DEFAULT_DEADLINE_SLACK
            + prompt_len / 1000.0
            + output_est * 0.02
        )

    return RequestInfo(
        request_id=request.request_id,
        prompt_len=prompt_len,
        output_len_est=output_est,
        arrival_time=request.arrival_time,
        deadline=deadline,
        slo_type=slo_type,
        ttft_slo=metadata.get("ttft_slo"),
        tbt_slo=metadata.get("tbt_slo"),
        output_tokens_generated=generated,
        first_token_time=getattr(request, "jitserve_first_token_time", None),
        metadata=metadata,
    )


def _is_reorderable(request: Any) -> bool:
    """True only for plain WAITING requests that hold no computed tokens.

    This is the same predicate vLLM's native cache-aware reorder uses: a
    request that is blocked or already partially computed owns its slot and
    must never be moved.
    """

    status = getattr(request, "status", None)
    if status is not None:
        status_name = getattr(status, "name", "")
        if status_name and status_name != "WAITING":
            return False
    if getattr(request, "num_computed_tokens", 0):
        return False
    return True


def reorder_waiting_by_gmax(
    scheduler: Any,
    adapter: JITServeSchedulerAdapter,
    now: float,
) -> dict[str, Any]:
    """Reorder the head of ``scheduler.waiting`` using GMAX suggestions.

    The reordering is deliberately confined to plain WAITING requests at the
    head, mirroring vLLM's own cache-aware reordering.  Requests that hold KV
    blocks or are already partially computed keep their exact positions.

    Only FCFS queues should call this: PriorityRequestQueue orders requests by
    a heap invariant that this positional reorder would violate.
    """

    start = time.perf_counter()
    config: GMaxConfig = adapter.config
    if not config.enabled:
        return {"enabled": False, "selection_overhead_ms": 0.0}

    policy_obj = getattr(scheduler, "policy", None)
    policy_name = getattr(policy_obj, "name", "")
    if policy_name and policy_name != "FCFS":
        return {"enabled": False, "reason": "non_fcfs_queue", "selection_overhead_ms": 0.0}

    queue = scheduler.waiting
    window = config.candidate_window or max(config.batch_size * 4, 8)

    # Mirror vLLM's native reorder semantics: take a contiguous prefix window
    # of the queue, but only permute the slots that hold plain WAITING requests
    # without computed tokens.  Requests that are already partially computed or
    # in another status keep their exact slot, so nothing is moved past them.
    head = list(itertools.islice(queue, window))
    if len(head) < 2:
        return {"enabled": True, "candidates": len(head), "reordered": False,
                "selection_overhead_ms": (time.perf_counter() - start) * 1000.0}

    slots = [
        index
        for index, request in enumerate(head)
        if _is_reorderable(request)
    ]

    # Register reorderable requests with the SLO tracker so analyzer state is live.
    # This is the minimal hook: full TTFT/TBT events still need engine-side
    # callbacks (see docs/audit_report.md for the honest scope).
    reorderable = [head[index] for index in slots]
    for request in reorderable:
        if request.request_id not in adapter.tracker.states():
            adapter.on_arrival(request_to_info(request, now), timestamp=request.arrival_time)

    views = [request_to_info(request, now) for request in reorderable]
    scored = adapter.policy.score(views, now=now, states=adapter.tracker.states())
    candidates = adapter.policy.filter_candidates(scored)
    batch = adapter.policy.select_scored_batch(candidates)
    batch_ids = [item.request.request_id for item in batch]
    overhead_ms = (time.perf_counter() - start) * 1000.0
    adapter.last_selection = {
        "candidate_count": len(head),
        "selected_count": len(batch_ids),
        "selected_request_ids": batch_ids,
        "selection_overhead_ms": overhead_ms,
    }
    if len(slots) < 2 or not batch_ids:
        return {"enabled": True, "candidates": len(head), "reordered": False,
                "selection_overhead_ms": overhead_ms}

    by_id = {request.request_id: request for request in reorderable}
    selected_set = set(batch_ids)
    ordered = [by_id[rid] for rid in batch_ids if rid in by_id]
    ordered.extend(
        request for request in reorderable if request.request_id not in selected_set
    )

    original_ids = [request.request_id for request in head]
    # Fill the reorderable slots with GMAX's order; every other slot is untouched.
    reordered = list(head)
    for slot, request in zip(slots, ordered):
        reordered[slot] = request
    ordered_ids = [request.request_id for request in reordered]
    if ordered_ids == original_ids:
        return {
            "enabled": True,
            "candidates": len(head),
            "reordered": False,
            "selected_request_ids": batch_ids,
            "selection_overhead_ms": overhead_ms,
        }

    queue.remove_requests(head)
    for request in reversed(reordered):
        queue.prepend_request(request)

    # Number of queue slots whose occupant actually changed (not the number of
    # candidates considered).  This is the honest "reordered" count.
    reordered_count = sum(a != b for a, b in zip(original_ids, ordered_ids))
    logger.info(
        "JITServe GMAX reorder: candidates=%s slots=%s selected=%s before=%s after=%s "
        "reordered_count=%d overhead_ms=%.6f",
        len(head),
        slots,
        batch_ids,
        original_ids,
        ordered_ids,
        reordered_count,
        overhead_ms,
    )
    return {
        "enabled": True,
        "candidates": len(head),
        "reordered": True,
        "selected_request_ids": batch_ids,
        "selection_overhead_ms": overhead_ms,
    }
