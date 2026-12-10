import unittest

from jitserve_v1 import RequestInfo, SLOTracker, SLOType


class TestSLOTracker(unittest.TestCase):
    def test_deadline_met(self):
        tracker = SLOTracker()
        request = RequestInfo("r1", 128, output_len_est=3, deadline=0.30)
        tracker.on_request_arrival(request, timestamp=0.0)
        tracker.on_first_token("r1", timestamp=0.05)
        tracker.on_token_generated("r1", timestamp=0.10)
        tracker.on_token_generated("r1", timestamp=0.15)
        tracker.on_token_generated("r1", timestamp=0.20)
        state = tracker.on_request_finished("r1", timestamp=0.25, output_tokens=3)
        self.assertTrue(state.slo_met)
        self.assertAlmostEqual(state.ttft, 0.05)
        self.assertAlmostEqual(state.avg_tbt, 0.05)

    def test_deadline_violated(self):
        tracker = SLOTracker()
        request = RequestInfo("r2", 128, output_len_est=1, deadline=0.30)
        tracker.on_request_arrival(request, timestamp=0.0)
        tracker.on_token_generated("r2", timestamp=0.10)
        state = tracker.on_request_finished("r2", timestamp=0.40, output_tokens=1)
        self.assertFalse(state.slo_met)

    def test_latency_slo_violated_by_ttft(self):
        tracker = SLOTracker()
        request = RequestInfo(
            "r3",
            128,
            output_len_est=1,
            slo_type=SLOType.LATENCY,
            ttft_slo=0.5,
            tbt_slo=0.1,
        )
        tracker.on_request_arrival(request, timestamp=0.0)
        tracker.on_first_token("r3", timestamp=0.6)
        tracker.on_token_generated("r3", timestamp=0.65)
        state = tracker.on_request_finished("r3", timestamp=0.70, output_tokens=1)
        self.assertFalse(state.slo_met)

    def test_unknown_request_raises(self):
        tracker = SLOTracker()
        with self.assertRaises(KeyError):
            tracker.on_token_generated("missing", timestamp=1.0)


if __name__ == "__main__":
    unittest.main()
