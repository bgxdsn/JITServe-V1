# GMAX 第一版算法说明

本项目实现的是 JITServe 思想的**可测试简化版**，不是论文全部机制。

## 1. Request Analyzer

对请求 `r`：

```text
output_rem = max(output_len_est - output_tokens_generated, 0)
t_prefill ≈ prompt_len / prefill_tokens_per_second + prefill_fixed_overhead
t_decode ≈ output_rem × decode_time_per_token
t_gen = t_prefill + t_decode
```

如果请求已经完成或 `output_rem == 0`，优先级为 0。

## 2. Deadline-sensitive 带宽需求

```text
t_rem = deadline - now
bw(r) = t_gen / t_rem
```

- `t_rem <= 0`：请求已违约，`feasible = False`。
- `bw(r) <= 1`：理论上可满足 Deadline。
- `bw(r) > 1`：理论上无法满足。

## 3. Latency-sensitive 带宽需求

第一版用 TTFT 与 TBT 目标推导压力：

```text
bw_ttft = t_prefill / ttft_slo        （仅首 Token 前计算）
bw_tbt  = decode_time_per_token / tbt_slo
bw(r)   = max(bw_ttft, bw_tbt)
```

这与 Deadline 公式不同，避免把所有请求都错误地套进 Deadline 模型。

## 4. Goodput 与优先级

```text
goodput(r) = output_rem  if feasible else 0
Priority(r) = goodput(r) / max(bw(r), min_bandwidth)
```

`min_bandwidth` 只用于避免无显式 SLO 请求除零。

## 5. 候选过滤

```text
BP = max(Priority(r))                    （batch_priority_mode = "max"）
candidate if Priority(r) >= cutoff × BP
```

默认 `cutoff = 0.8`。把 `use_candidate_filtering=False` 可关闭该步骤做消融。

## 6. 分组滑窗选 Batch

1. 候选请求按 `prompt_len` 升序排序。
2. 用 `window_size` 滑动窗口，默认等于 `batch_size`。
3. 每个窗口得分 = 窗口内请求 Priority 之和。
4. 选择得分最高的窗口；得分相同时选择 prompt 长度方差更小的窗口。

把 `use_sliding_window=False` 即退化为 Priority-only 策略。

## 7. 已知简化

- 没有 QRF 输出长度预测器。
- 没有在线预测误差校正。
- 没有 SLO 感知 Preemption。
- 没有多请求依赖图。
- 时间模型是启发式常数，需用真实 trace 校准。
