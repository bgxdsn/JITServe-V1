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


if __name__ == "__main__":
    main()
