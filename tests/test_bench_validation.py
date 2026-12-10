import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bench_validation import validate_records  # noqa: E402

GOOD = {
    "error": None,
    "output_tokens": 64,
    "server_queue_time_ms": 1.0,
    "server_time_to_first_token_ms": 10.0,
    "server_generation_time_ms": 100.0,
}


class ValidationTest(unittest.TestCase):
    def test_complete_run_passes(self):
        report = validate_records([dict(GOOD) for _ in range(5)])
        self.assertTrue(report["ok"])
        self.assertEqual(report["problems"], [])
        self.assertAlmostEqual(report["coverage_server_queue_time"], 1.0)

    def test_zero_output_detected(self):
        record = dict(GOOD, output_tokens=0)
        report = validate_records([record])
        self.assertFalse(report["ok"])
        self.assertTrue(any("0 tokens" in p for p in report["problems"]))

    def test_missing_metrics_detected(self):
        record = dict(
            GOOD,
            server_queue_time_ms=None,
            server_time_to_first_token_ms=None,
            server_generation_time_ms=None,
        )
        report = validate_records([record])
        self.assertFalse(report["ok"])
        self.assertAlmostEqual(report["coverage_server_queue_time"], 0.0)

    def test_http_error_detected(self):
        report = validate_records([{"error": "RuntimeError: HTTP 500: boom"}])
        self.assertFalse(report["ok"])
        self.assertTrue(any("failed" in p for p in report["problems"]))

    def test_metrics_not_required_mode(self):
        record = dict(
            GOOD,
            server_queue_time_ms=None,
            server_time_to_first_token_ms=None,
            server_generation_time_ms=None,
        )
        report = validate_records([record], expect_metrics=False)
        self.assertTrue(report["ok"])

    def test_empty_input(self):
        report = validate_records([])
        self.assertFalse(report["ok"])
        self.assertIn("no requests recorded", report["problems"])


if __name__ == "__main__":
    unittest.main()
