import unittest

from jitserve_v1 import (
    AnalysisResult,
    GMaxConfig,
    GMaxPolicy,
    RequestAnalyzer,
    RequestInfo,
    SLOType,
    ScoredRequest,
)


BASE_CONFIG = GMaxConfig(
    decode_time_per_token=0.01,
    prefill_tokens_per_second=1000.0,
    prefill_fixed_overhead=0.0,
)


def make_request(
    request_id: str,
    prompt_len: int = 0,
    output_len: int = 100,
    deadline: float | None = 2.0,
    **kwargs,
) -> RequestInfo:
    return RequestInfo(
        request_id=request_id,
        prompt_len=prompt_len,
        output_len_est=output_len,
        arrival_time=0.0,
        deadline=deadline,
        slo_type=kwargs.pop("slo_type", SLOType.DEADLINE),
        **kwargs,
    )


def make_scored(request_id: str, prompt_len: int, priority: float) -> ScoredRequest:
    request = make_request(request_id, prompt_len=prompt_len, deadline=10.0)
    analysis = AnalysisResult(
        request_id=request_id,
        output_length_est=100,
        output_length_rem=100,
        remaining_time=10.0,
        estimated_generation_time=1.0,
        required_bandwidth=0.1,
        goodput=priority * 0.1,
        priority=priority,
        feasible=True,
    )
    return ScoredRequest(request=request, analysis=analysis, priority=priority)


class TestGMaxPolicy(unittest.TestCase):
    def test_01_priority_calculation(self):
        analyzer = RequestAnalyzer(BASE_CONFIG)
        result = analyzer.analyze(make_request("a", prompt_len=0, output_len=100, deadline=2.0), now=0.0)
        # t_gen = 100 * 0.01 = 1.0, bw = 1/2 = 0.5, goodput = 100, priority = 200.
        self.assertAlmostEqual(result.estimated_generation_time, 1.0)
        self.assertAlmostEqual(result.required_bandwidth, 0.5)
        self.assertAlmostEqual(result.goodput, 100.0)
        self.assertAlmostEqual(result.priority, 200.0)

    def test_02_deadline_changes_priority(self):
        analyzer = RequestAnalyzer(BASE_CONFIG)
        tight = analyzer.analyze(make_request("tight", deadline=2.0), now=0.0)
        loose = analyzer.analyze(make_request("loose", deadline=4.0), now=0.0)
        self.assertGreater(loose.priority, tight.priority)
        self.assertLess(loose.required_bandwidth, tight.required_bandwidth)

    def test_03_remaining_work_changes_analysis(self):
        analyzer = RequestAnalyzer(BASE_CONFIG)
        short = analyzer.analyze(make_request("short", prompt_len=1000, output_len=10), now=0.0)
        long = analyzer.analyze(make_request("long", prompt_len=1000, output_len=100), now=0.0)
        self.assertGreater(long.output_length_rem, short.output_length_rem)
        self.assertGreater(long.estimated_generation_time, short.estimated_generation_time)
        self.assertGreater(long.required_bandwidth, short.required_bandwidth)
        self.assertAlmostEqual(long.priority, long.goodput / long.required_bandwidth)

    def test_04_candidate_filtering(self):
        # B=2 -> BP = 2nd highest = 80, threshold = 0.8*80 = 64.
        policy = GMaxPolicy(GMaxConfig(cutoff=0.8, batch_size=2))
        scored = [make_scored("r0", 100, 100), make_scored("r1", 120, 80), make_scored("r2", 150, 20)]
        filtered = policy.filter_candidates(scored)
        self.assertEqual([item.request.request_id for item in filtered], ["r0", "r1"])

    def test_04b_batch_priority_is_kth_not_max(self):
        # Paper: BP = Priority(r_B), the B-th highest, not the maximum.
        scored = [
            make_scored("r0", 100, 100),
            make_scored("r1", 120, 80),
            make_scored("r2", 150, 60),
            make_scored("r3", 200, 40),
        ]
        kth = GMaxPolicy(GMaxConfig(batch_size=2))
        maxmode = GMaxPolicy(GMaxConfig(batch_size=2, batch_priority_mode="max"))
        self.assertAlmostEqual(kth.batch_priority(scored), 80.0)
        self.assertAlmostEqual(maxmode.batch_priority(scored), 100.0)
        # With kth BP=80 and cutoff=0.9, threshold=72 -> keep 100, 80.
        kth.config.cutoff = 0.9
        self.assertEqual(
            [item.request.request_id for item in kth.filter_candidates(scored)],
            ["r0", "r1"],
        )

    def test_05_prompt_length_sorting(self):
        policy = GMaxPolicy(GMaxConfig())
        scored = [make_scored("d", 900, 1), make_scored("a", 100, 1), make_scored("c", 150, 1), make_scored("b", 120, 1)]
        windows = policy._sliding_windows(scored, 3)
        self.assertEqual([item.request.prompt_len for item in windows[0]], [100, 120, 150])
        self.assertEqual([item.request.prompt_len for item in windows[1]], [120, 150, 900])

    def test_06_sliding_window_selection(self):
        cfg = GMaxConfig(batch_size=3, cutoff=0.0, use_sliding_window=True)
        policy = GMaxPolicy(cfg)
        requests = [
            make_request("a", prompt_len=100, output_len=10),
            make_request("b", prompt_len=120, output_len=10),
            make_request("c", prompt_len=150, output_len=10),
            make_request("d", prompt_len=900, output_len=10),
            make_request("e", prompt_len=950, output_len=10),
        ]
        scored = policy.score(requests, now=0.0)
        for item, priority in zip(scored, [50, 50, 50, 60, 60]):
            item.priority = priority
            item.analysis.priority = priority
        selected = [item.request.prompt_len for item in policy.select_scored_batch(policy.filter_candidates(scored))]
        self.assertEqual(selected, [150, 900, 950])

        cfg_priority_only = GMaxConfig(batch_size=3, cutoff=0.0, use_sliding_window=False)
        priority_only = GMaxPolicy(cfg_priority_only)
        scored_2 = priority_only.score(requests, now=0.0)
        for item, priority in zip(scored_2, [50, 50, 50, 60, 60]):
            item.priority = priority
        selected_2 = [item.request.prompt_len for item in priority_only.select_scored_batch(priority_only.filter_candidates(scored_2))]
        self.assertEqual(selected_2, [900, 950, 100])

    def test_07_empty_queue(self):
        policy = GMaxPolicy(BASE_CONFIG)
        self.assertEqual(policy.select_candidates([], now=0.0), [])

    def test_08_single_request(self):
        policy = GMaxPolicy(BASE_CONFIG)
        request = make_request("only", prompt_len=128, output_len=64)
        self.assertEqual(policy.select_candidates([request], now=0.0), [request])

    def test_09_finished_request_not_rescheduled(self):
        policy = GMaxPolicy(BASE_CONFIG)
        finished = make_request("done", prompt_len=128, output_len=64, finish_time=1.0)
        waiting = make_request("wait", prompt_len=128, output_len=64)
        selected = policy.select_candidates([finished, waiting], now=0.0)
        self.assertEqual([request.request_id for request in selected], ["wait"])


if __name__ == "__main__":
    unittest.main()
