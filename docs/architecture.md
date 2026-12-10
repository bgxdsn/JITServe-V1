# 架构说明

## 分层边界

```text
请求 / Trace / SLO Metadata
        ↓
JITServe CPU 侧模块
  RequestInfo → RequestAnalyzer → SLOTracker → GMaxPolicy
        ↓
Scheduler Adapter（选择建议 + 开销记录）
        ↓
[vLLM V1 原生 Scheduler：Token Budget / KV Cache / Prefix Cache / Preemption]
        ↓
[vLLM Model Runner / GPU Worker / Attention]
        ↓
RTX 5060 + Qwen3-0.6B
```

当前工作区实现的是前两层加 Scheduler Adapter。方括号部分是 WSL 中 vLLM 源码负责的范围，本次未直接修改。

## 请求生命周期

1. `on_arrival`：创建 SLO 状态，记录 arrival_time。
2. `select_for_schedule`：分析 WAITING 请求，返回 GMAX 建议选择的请求列表。
3. `on_first_token`：记录 TTFT。
4. `on_token_generated`：记录每个输出 Token 时间戳，计算 TBT。
5. `on_finished`：判定 Deadline / TTFT / TBT 是否满足，更新 Goodput 统计。

## 模块职责

| 模块 | 职责 | 不负责 |
| --- | --- | --- |
| `request_analyzer.py` | 估算剩余生成时间、带宽需求、Goodput、Priority | QRF 训练、真实 GPU 计时 |
| `slo_tracker.py` | 维护请求级 SLO 时间戳与结果 | 决定下一个 Batch |
| `gmax_policy.py` | 候选过滤、排序、滑窗选组 | KV Cache 分配、抢占 |
| `metrics.py` | 汇总 Goodput、SLO 达成率、分位数 | 采集 GPU 利用率 |
| `scheduler_adapter.py` | 模拟调度钩子、记录选择开销 | 执行模型推理 |
