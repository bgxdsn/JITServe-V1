"""Add ablation env switches to the already-patched scheduler.py.

Run in WSL:

    python3 /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47/scripts/patch_ablation_wsl.py
"""

from pathlib import Path

SCHEDULER = Path.home() / "vllm-opt/vllm-src/vllm/v1/core/sched/scheduler.py"

OLD = (
    "                    batch_size=self.max_num_running_reqs,\n"
    '                    cutoff=float(os.environ.get("JITSERVE_CUTOFF", "0.8")),\n'
    "                )\n"
)

NEW = (
    "                    batch_size=self.max_num_running_reqs,\n"
    '                    cutoff=float(os.environ.get("JITSERVE_CUTOFF", "0.8")),\n'
    '                    use_candidate_filtering=os.environ.get(\n'
    '                        "JITSERVE_NO_FILTER", "0"\n'
    '                    ) != "1",\n'
    '                    use_sliding_window=os.environ.get(\n'
    '                        "JITSERVE_NO_WINDOW", "0"\n'
    '                    ) != "1",\n'
    "                )\n"
)


def main() -> None:
    text = SCHEDULER.read_text(encoding="utf-8")
    if "JITSERVE_NO_FILTER" in text:
        raise SystemExit("ablation switches already applied; aborting")
    if OLD not in text:
        raise SystemExit("anchor not found; scheduler.py may have changed")
    SCHEDULER.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"ablation switches added to {SCHEDULER}")


if __name__ == "__main__":
    main()
