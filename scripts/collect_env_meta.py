#!/usr/bin/env python3
"""Collect environment metadata for reproducible benchmark runs.

Run inside WSL with the venv python.  Emits a single JSON object on stdout:

    /home/jhb/vllm-opt/.venv/bin/python collect_env_meta.py [--expect-vllm-sha X]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def git_sha(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def git_branch(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def gpu_info() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        first = out.stdout.strip().splitlines()[0]
        name, memory, driver = [part.strip() for part in first.split(",")]
        return {"name": name, "memory_mib": int(memory), "driver": driver}
    except Exception:  # noqa: BLE001
        return {"name": None, "memory_mib": None, "driver": None}


def versions() -> dict:
    info = {"python": sys.version.split()[0]}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        info["torch"] = None
        info["cuda"] = None
    try:
        import vllm
        info["vllm"] = getattr(vllm, "__version__", None)
        info["vllm_source"] = os.path.dirname(vllm.__file__)
    except Exception:  # noqa: BLE001
        info["vllm"] = None
        info["vllm_source"] = None
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-repo", default=str(Path.home() / "vllm-opt/vllm-src"))
    parser.add_argument("--jitserve-repo", default=str(Path.home() / "vllm-opt"))
    parser.add_argument("--expect-vllm-sha", default=None)
    args = parser.parse_args()

    vllm_repo = Path(args.vllm_repo)
    sha = git_sha(vllm_repo)

    if args.expect_vllm_sha:
        if sha is None:
            print(f"ERROR: cannot read git SHA from {vllm_repo}", file=sys.stderr)
            raise SystemExit(2)
        if not sha.startswith(args.expect_vllm_sha):
            print(
                f"ERROR: vLLM fork SHA mismatch: expected {args.expect_vllm_sha}, "
                f"found {sha} ({git_branch(vllm_repo)})",
                file=sys.stderr,
            )
            raise SystemExit(2)

    jitserve_sha = git_sha(Path(args.jitserve_repo)) or os.environ.get(
        "JITSERVE_GIT_SHA"
    )

    meta = {
        "vllm_git_sha": sha,
        "vllm_git_branch": git_branch(vllm_repo),
        "vllm_source_path": str(vllm_repo),
        "jitserve_git_sha": jitserve_sha,
        "gpu": gpu_info(),
        "versions": versions(),
    }
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
