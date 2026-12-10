# JITServe-V1 integration branch

This branch is a secondary-development fork of **vLLM v0.35.0**, pinned to upstream
commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`.

It contains the complete, runnable source-level integration of JITServe-V1:

- `vllm/v1/core/sched/jitserve/` — SLO-aware scheduling package (9 modules).
- `vllm/v1/core/sched/scheduler.py` — reorders the WAITING head before native
  scheduling. Token budget, KV cache, prefix cache, chunked prefill and
  preemption remain untouched. Gated by `JITSERVE_ENABLED`.
- `vllm/v1/engine/core.py` — reads request-level SLO metadata from OpenAI
  `vllm_xargs` and stores a monotonic deadline on the `Request`.

## Enable / disable

```
JITSERVE_ENABLED=0   # native vLLM FCFS (baseline)
JITSERVE_ENABLED=1   # GMAX scheduling (default cutoff 0.8)
```

Optional ablation switches: `JITSERVE_CUTOFF`, `JITSERVE_NO_FILTER`,
`JITSERVE_NO_WINDOW`.

## Scope and reproducibility

This is an adaptation of the JITServe scheduling ideas, not a full paper
reproduction. The upstream commit is fixed so the diff against vanilla vLLM is
deterministic. See `bgxdsn/JITServe-V1` for the algorithm rationale, design
differences, experiments, audit report and resume guidance.
