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
    "model": {"fingerprint": "config:abc/weights:123"},
}

LOAD_OK = {"rate": 2.0, "count": 40, "deadline_slack": 4.0}
SERVER_ARGS_OK = "--dtype half --max-model-len 2048"


def summary(
    seed: int,
    validation_ok: bool = True,
    env: dict | None = None,
    load: dict | None = None,
    server_args: str | None = None,
    trace_file: str | None = None,
    trace_requests: int | None = None,
) -> dict:
    return {
        "_path": f"x_s{seed}_summary.json",
        "run": {
            "seed": seed,
            "trace_file": trace_file or f"trace_s{seed}.jsonl",
            "trace_requests": 40 if trace_requests is None else trace_requests,
        },
        "validation": {"ok": validation_ok, "problems": [] if validation_ok else ["bad"]},
        "environment": dict(env or ENV_OK),
        "load": dict(load or LOAD_OK),
        "server_args": server_args if server_args is not None else SERVER_ARGS_OK,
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

    def test_model_fingerprint_mismatch_rejected(self):
        other = summary(1, env={**ENV_OK, "model": {"fingerprint": "config:DEF"}})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1)}, {1: other})
        self.assertIn("model.fingerprint differs", str(ctx.exception))

    def test_load_mismatch_rejected(self):
        other = summary(1, load={**LOAD_OK, "rate": 1.0})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1)}, {1: other})
        self.assertIn("paired load differs", str(ctx.exception))

    def test_server_args_mismatch_rejected(self):
        other = summary(1, server_args="--dtype float")
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1)}, {1: other})
        self.assertIn("server_args differs", str(ctx.exception))

    def test_trace_file_mismatch_rejected(self):
        other = summary(1, trace_file="other_trace.jsonl")
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1)}, {1: other})
        self.assertIn("run.trace_file differs", str(ctx.exception))

    def test_trace_requests_mismatch_rejected(self):
        other = summary(1, trace_requests=20)
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1)}, {1: other})
        self.assertIn("run.trace_requests differs", str(ctx.exception))

    def test_missing_paired_field_rejected(self):
        bad = summary(1)
        del bad["server_args"]
        with self.assertRaises(SystemExit) as ctx:
            verify({1: summary(1)}, {1: bad})
        self.assertIn("missing server_args", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
