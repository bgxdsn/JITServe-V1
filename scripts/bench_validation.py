"""Completeness checks for benchmark-v2 request records.

Kept dependency-free so it can be unit-tested on Windows where aiohttp may not
be installed.  ``slo_bench_client_v2`` imports from here.
"""

from __future__ import annotations


def validate_records(records: list[dict], expect_metrics: bool = True) -> dict:
    """Check completeness before any aggregate is computed.

    Returns a coverage report and raises nothing; the caller decides whether a
    failed check is fatal (see ``--allow-incomplete``).
    """

    total = len(records)
    succeeded = [record for record in records if not record.get("error")]
    ok_output = [record for record in succeeded if record.get("output_tokens", 0) > 0]

    def coverage(field: str) -> float:
        if not succeeded:
            return 0.0
        present = sum(1 for record in succeeded if record.get(field) is not None)
        return present / len(succeeded)

    report = {
        "requests": total,
        "succeeded": len(succeeded),
        "with_output_tokens": len(ok_output),
        "coverage_server_queue_time": coverage("server_queue_time_ms"),
        "coverage_server_ttft": coverage("server_time_to_first_token_ms"),
        "coverage_server_generation_time": coverage("server_generation_time_ms"),
    }

    problems: list[str] = []
    if total == 0:
        problems.append("no requests recorded")
    if len(succeeded) != total:
        failed = sorted({r["error"] for r in records if r.get("error")})[:3]
        problems.append(f"{total - len(succeeded)} request(s) failed: " + "; ".join(failed))
    if len(ok_output) != len(succeeded):
        problems.append(
            f"{len(succeeded) - len(ok_output)} succeeded request(s) returned 0 tokens"
        )
    if expect_metrics:
        # Per-request metrics are the core evidence of this benchmark; a low
        # coverage means --enable-per-request-metrics was probably not active.
        for field in (
            "coverage_server_queue_time",
            "coverage_server_ttft",
            "coverage_server_generation_time",
        ):
            if report[field] < 1.0:
                problems.append(f"{field} = {report[field]:.2%} (< 100%)")

    report["ok"] = not problems
    report["problems"] = problems
    return report
