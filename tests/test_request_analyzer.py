import unittest

from jitserve_v1 import GMaxConfig, RequestAnalyzer, RequestInfo, SLOType


class TestRequestAnalyzer(unittest.TestCase):
    def test_deadline_passed_is_infeasible(self):
        analyzer = RequestAnalyzer(GMaxConfig())
        request = RequestInfo("late", 128, output_len_est=64, deadline=1.0)
        result = analyzer.analyze(request, now=2.0)
        self.assertFalse(result.feasible)
        self.assertEqual(result.goodput, 0.0)
        self.assertEqual(result.priority, 0.0)

    def test_tbt_pressure(self):
        cfg = GMaxConfig(decode_time_per_token=0.02)
        analyzer = RequestAnalyzer(cfg)
        request = RequestInfo(
            "tbt",
            128,
            output_len_est=10,
            slo_type=SLOType.LATENCY,
            tbt_slo=0.01,
        )
        result = analyzer.analyze(request, now=0.0)
        self.assertAlmostEqual(result.required_bandwidth, 2.0)
        self.assertFalse(result.feasible)
        self.assertEqual(result.priority, 0.0)

    def test_no_deadline_has_zero_pressure(self):
        analyzer = RequestAnalyzer(GMaxConfig())
        request = RequestInfo("free", 128, output_len_est=10)
        result = analyzer.analyze(request, now=0.0)
        self.assertEqual(result.required_bandwidth, 0.0)
        self.assertTrue(result.feasible)
        self.assertGreater(result.priority, 0.0)

    def test_completed_request_has_zero_priority(self):
        analyzer = RequestAnalyzer(GMaxConfig())
        request = RequestInfo("done", 128, output_len_est=10, finish_time=1.0)
        result = analyzer.analyze(request, now=0.0)
        self.assertEqual(result.priority, 0.0)
        self.assertEqual(result.output_length_rem, 0)


if __name__ == "__main__":
    unittest.main()
