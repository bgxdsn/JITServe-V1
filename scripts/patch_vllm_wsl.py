"""Apply the minimal JITServe-V1 patch to the WSL vLLM 0.35.0 source tree.

Run with python3 from WSL after copying the package:

    python3 /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47/scripts/patch_vllm_wsl.py
"""

from pathlib import Path

SCHEDULER = Path.home() / "vllm-opt/vllm-src/vllm/v1/core/sched/scheduler.py"
BACKUP = SCHEDULER.with_suffix(".py.jitserve.bak")

REPLACEMENTS = [
    (
        "import itertools\nimport time\n",
        "import itertools\nimport os\nimport time\n",
    ),
    (
        "from vllm.v1.core.sched.utils import check_stop, remove_all\n",
        "from vllm.v1.core.sched.jitserve import GMaxConfig, JITServeSchedulerAdapter\n"
        "from vllm.v1.core.sched.jitserve.vllm_bridge import reorder_waiting_by_gmax\n"
        "from vllm.v1.core.sched.utils import check_stop, remove_all\n",
    ),
    (
        "        self.cache_aware_threshold = (\n"
        "            self.scheduler_config.cache_aware_admission_threshold\n"
        "        )\n",
        "        self.cache_aware_threshold = (\n"
        "            self.scheduler_config.cache_aware_admission_threshold\n"
        "        )\n"
        "\n"
        "        # JITServe-V1: optional SLO-aware reordering of the WAITING queue.\n"
        "        self.jitserve = None\n"
        '        if os.environ.get("JITSERVE_ENABLED", "0") == "1":\n'
        "            self.jitserve = JITServeSchedulerAdapter(\n"
        "                GMaxConfig(\n"
        "                    enabled=True,\n"
        "                    batch_size=self.max_num_running_reqs,\n"
        '                    cutoff=float(os.environ.get("JITSERVE_CUTOFF", "0.8")),\n'
        '                    use_candidate_filtering=os.environ.get(\n'
        '                        "JITSERVE_NO_FILTER", "0"\n'
        '                    ) != "1",\n'
        '                    use_sliding_window=os.environ.get(\n'
        '                        "JITSERVE_NO_WINDOW", "0"\n'
        '                    ) != "1",\n'
        "                )\n"
        "            )\n",
    ),
    (
        "            if self.cache_aware_window and not defer_prefills:\n"
        "                self._reorder_waiting_by_cached_prefix()\n",
        "            if self.cache_aware_window and not defer_prefills:\n"
        "                self._reorder_waiting_by_cached_prefix()\n"
        "\n"
        "            # JITServe-V1: GMAX suggests an order for the next WAITING batch.\n"
        "            # Native allocation, token budget and preemption stay unchanged.\n"
        "            if self.jitserve is not None:\n"
        "                self.jitserve.reorder_stats = reorder_waiting_by_gmax(\n"
        "                    self, self.jitserve, scheduled_timestamp\n"
        "                )\n",
    ),
]


def main() -> None:
    text = SCHEDULER.read_text(encoding="utf-8")
    if "JITServe-V1: optional SLO-aware" in text:
        raise SystemExit("scheduler.py already patched; aborting")

    BACKUP.write_text(text, encoding="utf-8")
    for old, new in REPLACEMENTS:
        if old not in text:
            raise SystemExit(f"anchor not found in scheduler.py:\n{old[:120]!r}")
        text = text.replace(old, new, 1)

    SCHEDULER.write_text(text, encoding="utf-8")
    print(f"patched {SCHEDULER}")
    print(f"backup at {BACKUP}")


if __name__ == "__main__":
    main()
