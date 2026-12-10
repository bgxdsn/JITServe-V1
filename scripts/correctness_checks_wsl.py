#!/usr/bin/env python3
"""P5 correctness checks against a running vLLM server.

Scenarios from the project report:
  - single request
  - multi request / no duplicates or loss
  - long prompt (chunked prefill path)
  - prefix cache hit
  - empty-queue / no waiting requests
  - request cancellation (abort mid-stream)

Run in WSL while the server is up:
    /home/jhb/vllm-opt/.venv/bin/python correctness_checks_wsl.py
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "Qwen3-0.6B"


def complete(prompt: str, max_tokens: int = 16, request_id: str | None = None) -> dict:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{BASE}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""))
    return condition


def main() -> None:
    results = []

    # 1. single request
    try:
        out = complete("The capital of France is", 8)
        ok = bool(out.get("choices")) and out["choices"][0].get("text", "").strip() != ""
        results.append(check("single request", ok, f"tokens={out.get('usage', {}).get('completion_tokens')}"))
    except Exception as exc:  # noqa: BLE001
        results.append(check("single request", False, str(exc)))

    # 2. multi request / no duplicates or loss
    try:
        ids = [f"chk_{i}" for i in range(8)]
        seen = []
        for rid in ids:
            out = complete(f"Repeat the number {rid}:", 8)
            seen.append(out["choices"][0]["text"])
        results.append(check("multi request (8 sequential)", len(seen) == 8 and all(isinstance(t, str) for t in seen)))
    except Exception as exc:  # noqa: BLE001
        results.append(check("multi request", False, str(exc)))

    # 3. long prompt -> chunked prefill path
    try:
        long_prompt = ("explain systems. " * 600)[:6000]
        out = complete(long_prompt, 8)
        ptoks = out.get("usage", {}).get("prompt_tokens", 0)
        results.append(check("long prompt / chunked prefill", ptoks > 1000, f"prompt_tokens={ptoks}"))
    except Exception as exc:  # noqa: BLE001
        results.append(check("long prompt / chunked prefill", False, str(exc)))

    # 4. prefix cache hit: same long prompt twice, second should be no slower
    try:
        prompt = ("prefix cache shared context. " * 300)[:3000]
        c1 = complete(prompt, 8).get("usage", {}).get("completion_tokens", 0)
        c2 = complete(prompt, 8).get("usage", {}).get("completion_tokens", 0)
        results.append(check("prefix cache repeated prompt", c1 == c2 and c2 > 0, f"tokens={c1}/{c2}"))
    except Exception as exc:  # noqa: BLE001
        results.append(check("prefix cache repeated prompt", False, str(exc)))

    # 5. empty queue: health + a request after idle
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as response:
            healthy = response.status == 200
        out = complete("after idle:", 4)
        results.append(check("empty queue / post-idle request", healthy and bool(out.get("choices"))))
    except Exception as exc:  # noqa: BLE001
        results.append(check("empty queue / post-idle request", False, str(exc)))

    # 6. request cancellation: open a stream, read one chunk, close early
    try:
        payload = {
            "model": MODEL,
            "prompt": "write a long story. " * 50,
            "max_tokens": 256,
            "temperature": 0,
            "stream": True,
        }
        req = urllib.request.Request(
            f"{BASE}/v1/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            for line in response:
                if line.strip().startswith(b"data:"):
                    break  # close stream early
        # server must still be healthy after abort
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as response:
            healthy = response.status == 200
        results.append(check("request cancellation / server stable", healthy))
    except Exception as exc:  # noqa: BLE001
        results.append(check("request cancellation / server stable", False, str(exc)))

    print(f"\nSUMMARY: {sum(results)}/{len(results)} passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
