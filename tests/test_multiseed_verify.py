import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarize_multiseed import verify  # noqa: E402

ENV_OK = {
    "vllm_git_sha": "ebaa329",
    "jitserve_git_sha": "8d22d17",
    "vllm_dirty": False,
    "jitserve_dirty": False,
}


def summary(seed: int, validation_ok: bool = True, env: dict | None = None) -> dict:
    return {
        "_path": f"x_s{seed}_summary.json",
        "run": {"seed": seed},
        "validation": {"ok": validation_ok, "problems": [] if validation_ok else ["bad"]},
        "environment": dict(env or ENV_OK),
    }


class MultiSeedVerifyTest(unittest.TestCase):
    def test_matched_seeds_pass(self):
        verify(
            {1: summary(1), 2: summary(2)},
            {1: summary(1), 2: summary(2)},
        )

    def test_out_of_order_keys_still_pair(self):
        # Same seeds, different insertion order: must still pass.
        verify({2: summary(2), 1: summary(1)}, {1: summary(1), 2: summary(2)})

    def test_mismatched_seed_sets_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1), 2: summary(2)}, {1: summary(1), 3: summary(3)})
        self.assertIn("seed sets differ", str(ctx.exception))

    def test_failed_validation_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1, validation_ok=False)}, {1: summary(1)})
        self.assertIn("validation failed", str(ctx.exception))

    def test_missing_sha_rejected(self):
        bad = summary(1, env={**ENV_OK, "jitserve_git_sha": None})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: bad}, {1: summary(1)})
        self.assertIn("jitserve_git_sha", str(ctx.exception))

    def test_dirty_worktree_rejected(self):
        bad = summary(1, env={**ENV_OK, "jitserve_dirty": True})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: bad}, {1: summary(1)})
        self.assertIn("jitserve_dirty", str(ctx.exception))

    def test_inconsistent_shas_rejected(self):
        other = summary(2, env={**ENV_OK, "jitserve_git_sha": "deadbeef"})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1), 2: other}, {1: summary(1), 2: summary(2)})
        self.assertIn("inconsistent environment SHAs", str(ctx.exception))

    def test_empty_group_rejected(self):
        with self.assertRaises(SystemExit):
            verify({}, {1: summary(1)})


if __name__ == "__main__":
    unittest.main()
