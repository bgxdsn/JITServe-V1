"""Attach JITServe SLO metadata from OpenAI vllm_xargs to vLLM Request.

Run in WSL:

    python3 /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47/scripts/patch_slo_metadata_wsl.py
"""

from pathlib import Path

CORE = Path.home() / "vllm-opt/vllm-src/vllm/v1/engine/core.py"
BACKUP = CORE.with_suffix(".py.jitserve.bak")

REPLACEMENTS = [
    (
        "import gc\nimport os\n",
        "import gc\nimport json\nimport os\n",
    ),
    (
        "        req = Request.from_engine_core_request(\n"
        "            request, self.request_block_hasher, frontend_hashes\n"
        "        )\n"
        "        if req.use_structured_output:\n",
        "        req = Request.from_engine_core_request(\n"
        "            request, self.request_block_hasher, frontend_hashes\n"
        "        )\n"
        "        # JITServe-V1: attach SLO metadata sent through OpenAI vllm_xargs.\n"
        '        # Clients send: {"vllm_xargs": {"jitserve_slo": "<json string>"}}.\n'
        "        # deadline_slack is converted here to a monotonic deadline so\n"
        "        # it is comparable with the scheduler's time.monotonic() clock.\n"
        "        if params is not None and params.extra_args:\n"
        '            slo_json = params.extra_args.get("jitserve_slo")\n'
        "            if isinstance(slo_json, str):\n"
        "                try:\n"
        "                    slo = json.loads(slo_json)\n"
        "                    if isinstance(slo, dict):\n"
        '                        slack = slo.pop("deadline_slack", None)\n'
        '                        deadline_wall = slo.pop("deadline_wall", None)\n'
        "                        if deadline_wall is not None:\n"
        "                            # Client wall-clock deadline -> monotonic clock.\n"
        "                            slo[\"deadline\"] = time.monotonic() + (\n"
        "                                float(deadline_wall) - time.time()\n"
        "                            )\n"
        "                        elif slack is not None:\n"
        "                            slo[\"deadline\"] = time.monotonic() + float(slack)\n"
        "                        req.jitserve_slo = slo\n"
        "                except (TypeError, ValueError):\n"
        "                    pass\n"
        "        if req.use_structured_output:\n",
    ),
]


def main() -> None:
    text = CORE.read_text(encoding="utf-8")
    if "JITServe-V1: attach SLO metadata" in text:
        raise SystemExit("core.py already patched; aborting")

    BACKUP.write_text(text, encoding="utf-8")
    for old, new in REPLACEMENTS:
        if old not in text:
            raise SystemExit(f"anchor not found in core.py:\n{old[:160]!r}")
        text = text.replace(old, new, 1)

    CORE.write_text(text, encoding="utf-8")
    print(f"patched {CORE}")
    print(f"backup at {BACKUP}")


if __name__ == "__main__":
    main()
