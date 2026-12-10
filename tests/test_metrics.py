import unittest

from jitserve_v1 import RequestSLOState, SLOType, compute_metrics, percentile


def make_state(request_id, finish, tokens, met, arrival=0.0, ttft=0.1, token_times=None):
    return RequestSLOState(
        request_id=request_id,
        arrival_time=arrival,
        finish_time=finish,
        output_tokens=tokens,
        slo_met=met,
        ttft=ttft,
        slo_type=SLOType.DEADLINE,
        output_token_times=token_times or [],
    )


class TestMetrics(unittest.TestCase):
    def test_percentile(self):
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertIsNone(percentile([], 0.5))

    def test_compute_metrics(self):
        states = {
            "a": make_state("a", 1.0, 10, True, token_times=[0.1, 0.2, 0.3]),
            "b": make_state("b", 2.0, 5, False, token_times=[0.1, 0.5]),
        }
        metrics = compute_metrics(states, window_duration=2.0)
        self.assertEqual(metrics["finished_requests"], 2)
        self.assertEqual(metrics["slo_met_requests"], 1)
        self.assertAlmostEqual(metrics["slo_attainment"], 0.5)
        self.assertEqual(metrics["goodput_tokens"], 10)
        self.assertEqual(metrics["total_output_tokens"], 15)
        self.assertAlmostEqual(metrics["goodput_tokens_per_s"], 5.0)
        self.assertAlmostEqual(metrics["ttft_p50_ms"], 100.0)


if __name__ == "__main__":
    unittest.main()
