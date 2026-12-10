"""Add wall-clock deadline support to the already-patched EngineCore.

Run in WSL:

    python3 patch_deadline_wall_wsl.py
"""

from pathlib import Path

CORE = Path.home() / "vllm-opt/vllm-src/vllm/v1/engine/core.py"

OLD = (
    '                        slack = slo.pop("deadline_slack", None)\n'
    "                        if slack is not None:\n"
    '                            slo["deadline"] = time.monotonic() + float(slack)\n'
    "                        req.jitserve_slo = slo\n"
)

NEW = (
    '                        slack = slo.pop("deadline_slack", None)\n'
    '                        deadline_wall = slo.pop("deadline_wall", None)\n'
    "                        if deadline_wall is not None:\n"
    "                            # Convert the client's wall-clock absolute deadline\n"
    "                            # into the scheduler's monotonic clock.\n"
    '                            slo["deadline"] = time.monotonic() + (\n'
    "                                float(deadline_wall) - time.time()\n"
    "                            )\n"
    "                        elif slack is not None:\n"
    "                            # Legacy: slack measured from server receipt.\n"
    '                            slo["deadline"] = time.monotonic() + float(slack)\n'
    "                        req.jitserve_slo = slo\n"
)


def main() -> None:
    text = CORE.read_text(encoding="utf-8")
    if "deadline_wall" in text:
        raise SystemExit("deadline_wall already applied; aborting")
    if OLD not in text:
        raise SystemExit("anchor not found; core.py may have changed")
    CORE.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"deadline_wall support added to {CORE}")


if __name__ == "__main__":
    main()
