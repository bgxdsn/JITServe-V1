import sys
import tempfile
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


class MultiSeedVerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        for seed in (1, 2, 3):
            (cls.dir / f"trace_s{seed}.jsonl").write_text(
                f"seed={seed}\n", encoding="utf-8"
            )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def summary(
        self,
        seed: int,
        validation_ok: bool = True,
        env: dict | None = None,
        load: dict | None = None,
        server_args: str | None = None,
        trace_file: str | None = None,
        trace_requests: int | None = None,
        policy_name: str | None = None,
        enabled=None,
        trace_sha256: str | None = None,
    ) -> dict:
        run = {
            "seed": seed,
            "trace_file": trace_file or f"trace_s{seed}.jsonl",
            "trace_requests": 40 if trace_requests is None else trace_requests,
        }
        if trace_sha256 is not None:
            run["trace_sha256"] = trace_sha256
        name = policy_name if policy_name is not None else "fcfs"
        flag = enabled if enabled is not None else (0 if name == "fcfs" else 1)
        return {
            "_path": f"x_{name}_s{seed}_summary.json",
            "_dir": self.dir,
            "run": run,
            "validation": {"ok": validation_ok, "problems": [] if validation_ok else ["bad"]},
            "environment": dict(env or ENV_OK),
            "load": dict(load or LOAD_OK),
            "server_args": server_args if server_args is not None else SERVER_ARGS_OK,
            "policy": {"name": name, "JITSERVE_ENABLED": flag},
        }

    def pair(self, seed: int = 1, **kwargs):
        """Build a valid FCFS/GMAX pair; kwargs are applied to both."""
        return (
            {seed: self.summary(seed, policy_name="fcfs", enabled=0, **kwargs)},
            {seed: self.summary(seed, policy_name="gmax", enabled=1, **kwargs)},
        )

    def test_matched_seeds_pass(self):
        f = {1: self.summary(1), 2: self.summary(2)}
        g = {1: self.summary(1, policy_name="gmax", enabled=1),
             2: self.summary(2, policy_name="gmax", enabled=1)}
        verify(f, g)

    def test_out_of_order_keys_still_pair(self):
        # Same seeds, different insertion order: must still pass.
        f = {2: self.summary(2), 1: self.summary(1)}
        g = {1: self.summary(1, policy_name="gmax", enabled=1),
             2: self.summary(2, policy_name="gmax", enabled=1)}
        verify(f, g)

    def test_mismatched_seed_sets_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify(
                {1: self.summary(1), 2: self.summary(2)},
                {1: self.summary(1, policy_name="gmax", enabled=1),
                 3: self.summary(3, policy_name="gmax", enabled=1)},
            )
        self.assertIn("seed sets differ", str(ctx.exception))

    def test_failed_validation_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1, validation_ok=False)},
                   {1: self.summary(1, policy_name="gmax", enabled=1)})
        self.assertIn("validation failed", str(ctx.exception))

    def test_missing_sha_rejected(self):
        bad = self.summary(1, env={**ENV_OK, "jitserve_git_sha": None})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: bad}, {1: self.summary(1, policy_name="gmax", enabled=1)})
        self.assertIn("jitserve_git_sha", str(ctx.exception))

    def test_dirty_worktree_rejected(self):
        bad = self.summary(1, env={**ENV_OK, "jitserve_dirty": True})
        with self.assertRaises(SystemExit) as ctx:
            verify({1: bad}, {1: self.summary(1, policy_name="gmax", enabled=1)})
        self.assertIn("jitserve_dirty", str(ctx.exception))

    def test_inconsistent_shas_rejected(self):
        other = self.summary(2, env={**ENV_OK, "jitserve_git_sha": "deadbeef"})
        with self.assertRaises(SystemExit) as ctx:
            verify(
                {1: self.summary(1), 2: self.summary(2)},
                {1: self.summary(1, policy_name="gmax", enabled=1),
                 2: other},
            )
        self.assertIn("inconsistent environment SHAs", str(ctx.exception))

    def test_empty_group_rejected(self):
        with self.assertRaises(SystemExit):
            verify({}, {1: self.summary(1, policy_name="gmax", enabled=1)})

    def test_model_fingerprint_mismatch_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)},
                   {1: self.summary(1, policy_name="gmax", enabled=1,
                                    env={**ENV_OK, "model": {"fingerprint": "config:DEF"}})})
        self.assertIn("model.fingerprint differs", str(ctx.exception))

    def test_load_mismatch_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)},
                   {1: self.summary(1, policy_name="gmax", enabled=1,
                                    load={**LOAD_OK, "rate": 1.0})})
        self.assertIn("paired load differs", str(ctx.exception))

    def test_server_args_mismatch_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)},
                   {1: self.summary(1, policy_name="gmax", enabled=1,
                                    server_args="--dtype float")})
        self.assertIn("server_args differs", str(ctx.exception))

    def test_trace_file_mismatch_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)},
                   {1: self.summary(1, policy_name="gmax", enabled=1,
                                    trace_file="other_trace.jsonl")})
        self.assertIn("run.trace_file differs", str(ctx.exception))

    def test_trace_requests_mismatch_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)},
                   {1: self.summary(1, policy_name="gmax", enabled=1,
                                    trace_requests=20)})
        self.assertIn("run.trace_requests differs", str(ctx.exception))

    def test_missing_paired_field_rejected(self):
        g = self.summary(1, policy_name="gmax", enabled=1)
        del g["server_args"]
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)}, {1: g})
        self.assertIn("missing server_args", str(ctx.exception))

    # ---- new: policy switch binding ----
    def test_fcfs_policy_name_mismatch_rejected(self):
        bad = self.summary(1, policy_name="gmax", enabled=0)
        with self.assertRaises(SystemExit) as ctx:
            verify({1: bad}, {1: self.summary(1, policy_name="gmax", enabled=1)})
        self.assertIn("expected 'fcfs'", str(ctx.exception))

    def test_gmax_policy_name_mismatch_rejected(self):
        bad = self.summary(1, policy_name="fcfs", enabled=1)
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)}, {1: bad})
        self.assertIn("expected 'gmax'", str(ctx.exception))

    def test_fcfs_enabled_flag_mismatch_rejected(self):
        bad = self.summary(1, policy_name="fcfs", enabled=1)
        with self.assertRaises(SystemExit) as ctx:
            verify({1: bad}, {1: self.summary(1, policy_name="gmax", enabled=1)})
        self.assertIn("JITSERVE_ENABLED", str(ctx.exception))

    def test_gmax_enabled_flag_mismatch_rejected(self):
        bad = self.summary(1, policy_name="gmax", enabled=0)
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)}, {1: bad})
        self.assertIn("JITSERVE_ENABLED", str(ctx.exception))

    def test_string_enabled_flags_accepted(self):
        f = self.summary(1, policy_name="fcfs", enabled="0")
        g = self.summary(1, policy_name="gmax", enabled="true")
        verify({1: f}, {1: g})

    # ---- new: trace content SHA256 ----
    def test_trace_content_sha_mismatch_rejected(self):
        (self.dir / "trace_other.jsonl").write_text("different\n", encoding="utf-8")
        g = self.summary(1, policy_name="gmax", enabled=1,
                         trace_sha256="deadbeef" * 8)
        with self.assertRaises(SystemExit) as ctx:
            verify({1: self.summary(1)}, {1: g})
        self.assertIn("trace SHA256 differs", str(ctx.exception))

    def test_recorded_trace_sha_equal_passes(self):
        same = "a" * 64
        verify(
            {1: self.summary(1, trace_sha256=same)},
            {1: self.summary(1, policy_name="gmax", enabled=1, trace_sha256=same)},
        )

    def test_missing_trace_file_rejected(self):
        # Without a recorded hash and no local file, verification cannot pass.
        with self.assertRaises(SystemExit) as ctx:
            verify(
                {1: self.summary(1, trace_file="missing.jsonl")},
                {1: self.summary(1, policy_name="gmax", enabled=1, trace_file="missing.jsonl")},
            )
        self.assertIn("cannot verify trace content", str(ctx.exception))

    def test_missing_trace_file_allowed_when_disabled(self):
        verify(
            {1: self.summary(1, trace_file="missing.jsonl")},
            {1: self.summary(1, policy_name="gmax", enabled=1, trace_file="missing.jsonl")},
            check_trace_content=False,
        )


if __name__ == "__main__":
    unittest.main()
