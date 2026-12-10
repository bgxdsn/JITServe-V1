"""Integration check using real vLLM V1 objects.

Run inside WSL with the venv python:

    /home/jhb/vllm-opt/.venv/bin/python \
      /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47/tests/test_vllm_bridge_wsl.py
"""

from vllm import SamplingParams
from vllm.v1.core.sched.jitserve import GMaxConfig, JITServeSchedulerAdapter
from vllm.v1.core.sched.jitserve.vllm_bridge import reorder_waiting_by_gmax
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import Request


class DummyScheduler:
    def __init__(self):
        self.policy = SchedulingPolicy.FCFS
        self.waiting = FCFSRequestQueue()


def make_request(request_id, prompt_len, max_tokens, deadline):
    request = Request(
        request_id=request_id,
        prompt_token_ids=[1] * prompt_len,
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        arrival_time=0.0,
    )
    request.jitserve_slo = {"slo_type": "deadline", "deadline": deadline}
    return request


def main():
    scheduler = DummyScheduler()
    requests = [
        make_request("short", 128, 64, 2.0),
        make_request("medium", 512, 128, 4.0),
        make_request("long", 1024, 256, 8.0),
        make_request("urgent", 100, 30, 1.2),
    ]
    for request in requests:
        scheduler.waiting.add_request(request)

    adapter = JITServeSchedulerAdapter(
        GMaxConfig(
            batch_size=2,
            window_size=2,
            candidate_window=4,
            cutoff=0.0,
            decode_time_per_token=0.01,
            prefill_tokens_per_second=1000.0,
            prefill_fixed_overhead=0.0,
        )
    )

    before = [request.request_id for request in scheduler.waiting]
    stats = reorder_waiting_by_gmax(scheduler, adapter, now=0.0)
    after = [request.request_id for request in scheduler.waiting]

    print("before:", before)
    print("after: ", after)
    print("stats: ", stats)

    assert before == ["short", "medium", "long", "urgent"]
    assert stats["enabled"] is True
    assert stats["candidates"] == 4
    assert len(stats["selected_request_ids"]) == 2
    assert after[:2] == stats["selected_request_ids"]
    assert sorted(after) == sorted(before)
    print("VLLM_BRIDGE_INTEGRATION_OK")


def check_interleaved_precomputed_requests():
    """A real reorder must fire while precomputed requests keep their slots.

    Earlier versions of this test used requests whose priorities were already
    in the desired order, so ``reorder_waiting_by_gmax`` returned early and the
    queue-write path was never exercised.  Here the *later* plain WAITING
    requests get the tightest deadlines, so GMAX genuinely permutes slots while
    requests with ``num_computed_tokens > 0`` must not move.
    """

    scheduler = DummyScheduler()
    ids = ["w0", "p0", "w1", "p1", "w2", "p2", "w3"]
    # Priority here is goodput / bandwidth, and bandwidth grows as the deadline
    # tightens, so the *later* requests need looser deadlines to outrank the
    # front ones.  This guarantees a real permute of the reorderable slots.
    deadlines = {"w0": 3.0, "w1": 3.5, "w2": 60.0, "w3": 80.0}
    requests = []
    for index, rid in enumerate(ids):
        deadline = deadlines.get(rid, 30.0)
        request = make_request(rid, 256, 64, deadline)
        if rid.startswith("p"):
            request.num_computed_tokens = 5
        requests.append(request)
    for request in requests:
        scheduler.waiting.add_request(request)

    adapter = JITServeSchedulerAdapter(
        GMaxConfig(
            batch_size=2,
            window_size=2,
            candidate_window=8,
            cutoff=0.0,
            decode_time_per_token=0.01,
            prefill_tokens_per_second=1000.0,
            prefill_fixed_overhead=0.0,
        )
    )

    before = [request.request_id for request in scheduler.waiting]
    precomputed_slots_before = {
        index: rid
        for index, rid in enumerate(before)
        if rid.startswith("p")
    }

    stats = reorder_waiting_by_gmax(scheduler, adapter, now=0.0)
    after = [request.request_id for request in scheduler.waiting]

    # The write path must have actually run.
    assert stats["reordered"] is True, f"expected a real reorder, got {stats}"
    assert after != before, "queue order must change"

    # Every precomputed request keeps its exact index.
    for index, rid in precomputed_slots_before.items():
        assert after[index] == rid, (
            f"slot {index} held {rid} before but {after[index]} after"
        )

    # No request lost, no request duplicated.
    assert sorted(after) == sorted(before)

    # Relative order among plain WAITING requests is a permutation of the same set.
    assert sorted(rid for rid in after if rid.startswith("w")) == sorted(
        rid for rid in before if rid.startswith("w")
    )

    print("before (interleaved):", before)
    print("after  (interleaved):", after)
    print("stats  (interleaved):", {k: stats[k] for k in ("candidates", "reordered") if k in stats})
    print("INTERLEAVED_POSITION_OK")


def check_tracker_hook_coverage():
    """Document which SLO Tracker hooks are wired in the real engine path."""

    # The real bridge registers arrival only; first-token / token-generated /
    # finish callbacks are not connected to the vLLM engine yet.  This check
    # intentionally asserts the current, honest state so the limitation is
    # visible rather than silently assumed.
    import inspect
    from vllm.v1.core.sched.jitserve import vllm_bridge

    src = inspect.getsource(vllm_bridge.reorder_waiting_by_gmax)
    assert "on_arrival" in src
    assert "on_first_token" not in src
    assert "on_token_generated" not in src
    assert "on_finished" not in src
    print("TRACKER_HOOK_LIMITATION_DOCUMENTED: arrival only")


if __name__ == "__main__":
    main()
    check_interleaved_precomputed_requests()
    check_tracker_hook_coverage()
