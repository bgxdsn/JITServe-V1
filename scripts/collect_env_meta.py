#!/usr/bin/env python3
"""Collect environment metadata for reproducible benchmark runs.

Both repository SHAs are mandatory.  When expected SHAs are supplied they are
verified; a missing or mismatched SHA is a hard error, never a silent null.

Run inside WSL with the venv python:

    /home/jhb/vllm-opt/.venv/bin/python collect_env_meta.py \
        --vllm-repo /home/jhb/vllm-opt/vllm-src \
        --jitserve-repo /mnt/c/.../JITServe-V1 \
        --expect-vllm-sha <vLLM fork commit SHA> \
        --expect-jitserve-sha <JITServe-V1 commit SHA>

Both expected SHAs are mandatory placeholders above: replace them with the
actual HEAD of each checkout (e.g. `git -C <repo> rev-parse HEAD`).  Never copy
a historical SHA from a document; the prefix check will reject it.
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


def model_revision(model_path: str) -> dict:
    """Best-effort model snapshot metadata.

    ``revision`` is filled only when an explicit revision marker exists; for a
    plain local directory we derive ``fingerprint`` from config.json content and
    the primary weight file size, which is stable enough to identify a snapshot.
    """

    import hashlib

    root = Path(model_path)
    info: dict = {
        "path": model_path,
        "revision": None,
        "config_dtype": None,
        "fingerprint": None,
    }
    try:
        config_bytes = (root / "config.json").read_bytes()
        config = json.loads(config_bytes)
        info["config_dtype"] = config.get("torch_dtype") or config.get("dtype")
        config_hash = hashlib.sha256(config_bytes).hexdigest()[:12]
        weight_bytes = 0
        for weight in sorted(root.glob("*.safetensors")) + sorted(root.glob("*.bin")):
            weight_bytes += weight.stat().st_size
        info["fingerprint"] = f"config:{config_hash}/weights:{weight_bytes}"
    except Exception:  # noqa: BLE001
        pass

    if root.name.startswith("models--"):
        info["revision"] = root.name.split("--")[-1]
    rev_file = root / "REVISION"
    if rev_file.exists():
        try:
            info["revision"] = rev_file.read_text(encoding="utf-8").strip()
        except Exception:  # noqa: BLE001
            pass
    return info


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


def git_is_dirty(repo: Path) -> bool:
    """True when the worktree has uncommitted or untracked changes."""

    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20, check=True,
        )
        return bool(out.stdout.strip())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: git status failed for {repo}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def git_dirty_files(repo: Path, limit: int = 10) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20, check=True,
        )
        return [line for line in out.stdout.splitlines() if line.strip()][:limit]
    except Exception:  # noqa: BLE001
        return []


def require_clean(label: str, repo: Path) -> None:
    if git_is_dirty(repo):
        detail = "\n    ".join(git_dirty_files(repo))
        print(
            f"ERROR: {label} worktree is not CLEAN at {repo};\n"
            f"    {detail}\n"
            "    commit or remove these changes before running the benchmark",
            file=sys.stderr,
        )
        raise SystemExit(2)


def require_sha(label: str, sha: str | None, expected: str, repo: Path) -> str:
    """Return the verified SHA or exit non-zero.  Never allow a silent null."""

    if sha is None:
        print(
            f"ERROR: cannot resolve {label} git SHA from {repo}; "
            "point --*-repo at an actual git worktree",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if not sha.startswith(expected):
        print(
            f"ERROR: {label} SHA mismatch: expected {expected}, found {sha}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-repo", default=str(Path.home() / "vllm-opt/vllm-src"))
    parser.add_argument("--jitserve-repo", required=True)
    parser.add_argument("--expect-vllm-sha", required=True)
    parser.add_argument("--expect-jitserve-sha", required=True)
    parser.add_argument("--model-path", default="/home/jhb/huggingface/Qwen3-0.6B")
    parser.add_argument("--model-name", default="Qwen3-0.6B")
    parser.add_argument("--served-dtype", default="half")
    args = parser.parse_args()

    vllm_repo = Path(args.vllm_repo)
    jitserve_repo = Path(args.jitserve_repo)

    # A dirty worktree means the SHA no longer identifies the code that runs.
    require_clean("vLLM", vllm_repo)
    require_clean("JITServe-V1", jitserve_repo)

    vllm_sha = require_sha("vLLM", git_sha(vllm_repo), args.expect_vllm_sha, vllm_repo)
    jitserve_sha = require_sha(
        "JITServe-V1", git_sha(jitserve_repo), args.expect_jitserve_sha, jitserve_repo
    )

    meta = {
        "vllm_git_sha": vllm_sha,
        "vllm_git_branch": git_branch(vllm_repo),
        "vllm_source_path": str(vllm_repo),
        "vllm_dirty": False,
        "jitserve_git_sha": jitserve_sha,
        "jitserve_git_branch": git_branch(jitserve_repo),
        "jitserve_repo_path": str(jitserve_repo),
        "jitserve_dirty": False,
        "model": {
            "name": args.model_name,
            **model_revision(args.model_path),
            "served_dtype": args.served_dtype,
        },
        "gpu": gpu_info(),
        "versions": versions(),
    }
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
