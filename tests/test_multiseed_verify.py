import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarize_multiseed import verify  # noqa: E402


def summary(seed: int, validation_ok: bool = True) -> dict:
    return {
        "_path": f"x_s{seed}_summary.json",
        "run": {"seed": seed},
        "validation": {"ok": validation_ok, "problems": [] if validation_ok else ["bad"]},
        "environment": {"vllm_git_sha": "ebaa329", "jitserve_git_sha": "65980a3"},
    }


class MultiSeedVerifyTest(unittest.TestCase):
    def test_matched_seeds_pass(self):
        verify({
            "fcfs": [summary(1), summary(2)],
            "gmax": [summary(1), summary(2)],
        })

    def test_mismatched_seed_sets_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({
                "fcfs": [summary(1), summary(2)],
                "gmax": [summary(1), summary(3)],
            })
        self.assertIn("seed sets differ", str(ctx.exception))

    def test_failed_validation_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({
                "fcfs": [summary(1, validation_ok=False)],
                "gmax": [summary(1)],
            })
        self.assertIn("validation failed", str(ctx.exception))

    def test_missing_sha_rejected(self):
        bad = summary(1)
        bad["environment"]["jitserve_git_sha"] = None
        with self.assertRaises(SystemExit) as ctx:
            verify({"fcfs": [bad], "gmax": [summary(1)]})
        self.assertIn("jitserve_git_sha", str(ctx.exception))

    def test_empty_group_rejected(self):
        with self.assertRaises(SystemExit):
            verify({"fcfs": [], "gmax": [summary(1)]})


if __name__ == "__main__":
    unittest.main()
