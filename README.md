# JITServe-V1

**基于 vLLM V1 的 SLO 感知 LLM 推理调度优化系统**

以 vLLM 0.35.0 为推理底座，将 JITServe 的 SLO-aware 调度思想（Request Analyzer / SLO Tracker / GMAX）适配到 vLLM V1 Scheduler，并在 RTX 5060 8GB + Qwen3-0.6B 上完成真实推理实验。

## 仓库分工

项目采用双仓库交付，职责分离：

- **算法与文档仓库（本仓库）**：`bgxdsn/JITServe-V1`。记录算法实现思路、设计差异、实验方案与结果、审计结论、简历写法；同时保留独立可测试的 CPU 侧算法包、可 `git apply` 的源码补丁与实验工具链。
- **源码集成仓库（vLLM fork）**：[`bgxdsn/vllm`](https://github.com/bgxdsn/vllm) 的 [`feature/jitserve-v1-integration`](https://github.com/bgxdsn/vllm/tree/feature/jitserve-v1-integration) 分支。承载完整的 vLLM 源码级改造，基于上游固定 commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`（v0.35.0）。检出该分支即可得到包含全部集成改动的完整 vLLM，可与上游逐行对比。分支根目录的 `JITSERVE_README.md` 说明了改动点与运行开关。

本仓库的 `patches/vllm_gmax.patch` 与该 fork 分支内容等价，供不检出完整 vLLM 时审阅差异使用。两者的对应关系与接入细节见 `docs/scheduler_integration.md`。

## 项目亮点

- **真实源码集成，而非外部模拟**：在 vLLM 0.35.0 的 `scheduler.py` 中做 4 处最小侵入修改，新增 `jitserve/` 包，通过环境变量开关 FCFS / GMAX，保留原生 KV Cache、Token Budget、Prefix Cache、Chunked Prefill 与 Preemption。
- **SLO metadata 端到端打通**：利用 OpenAI 兼容的 `vllm_xargs` 字段把请求级 Deadline 传进 EngineCore，并转换为单调时钟 deadline，供 GMAX 在每轮调度中使用。
- **策略确实在运行**：服务日志中可直接看到每轮 `JITServe GMAX reorder` 记录，队首顺序被真实改变，而不是只在单测中验证。
- **完整可复现实验链**：Poisson 并发负载生成 → 请求级 token 时间戳 → Goodput/SLO/TTFT/TBT/P95 指标 → FCFS 对照 → 消融入口。
- **双仓库交付**：本仓库保留独立可测试算法包、补丁与实验；完整源码集成位于 vLLM fork 的独立分支，二者通过固定 commit 与 `patches/vllm_gmax.patch` 关联。

## 实验结果摘要

**最终数据采用修复计时缺陷后的 benchmark v2**（预生成同一 Trace、异步精确派发、统一 Deadline 起点；详见 `docs/audit_report.md` 问题 7）。主实验（λ=2.0, N=40, seed=1, slack=4.0）：

| 指标 | FCFS | GMAX | 变化 |
| --- | --- | --- | --- |
| SLO 达成率 | 0.500 | 0.575 | +7.5 pp |
| Goodput (tokens) | 2112 | 2240 | +6.1% |
| 客户端调度延迟 P95 | 0.060 ms | 0.039 ms | 无线程池排队 |
| 服务端排队 P95 | 5145 ms | 13402 ms | **+160%（变差）** |
| E2E P95（从目标到达） | 8170 ms | 20009 ms | **+145%（变差）** |

**结论**：严格计时下 GMAX 仍小幅提升 SLO 达成率与 Goodput，但显著恶化服务端排队与 E2E 尾延迟——符合"优先满足紧急请求、牺牲长请求"的 Goodput 导向调度权衡。此前 v1 benchmark 的 +20.7% Goodput / +12.5pp SLO 属初步结果，**不再作为性能结论**；完整分析与请求级数据在 `docs/experiment_report.md` 第 0 节与 `bench-results/jitserve/v2/`。

低负载（λ=1.0）、多 seed 重复与消融实验为 v1 benchmark 采集，仅作趋势参考，不作为严格性能结论。

## 目录结构

```text
工作区（Windows）
├── jitserve_v1/             独立算法包（可在无 GPU 环境运行）
│   ├── config.py              GMaxConfig / SLOType
│   ├── models.py              RequestInfo / RequestSLOState / AnalysisResult
│   ├── request_analyzer.py    启发式剩余工作量与带宽估算
│   ├── slo_tracker.py         Deadline / TTFT / TBT 追踪
│   ├── gmax_policy.py         候选过滤 + 按 Prompt 长度滑窗选组
│   ├── metrics.py             Goodput / SLO / 分位数
│   ├── scheduler_adapter.py   调度钩子模拟与开销记录
│   └── vllm_bridge.py         vLLM Request ↔ RequestInfo 桥接
├── tests/                    19 个 unittest（全部通过）
├── scripts/                  自检、Trace、微基准、补丁、实验编排
├── experiments/              配置、Trace、结果
├── docs/                     架构、算法、源码接入、实验报告
└── patches/vllm_gmax.patch   可直接应用的源码补丁

WSL（~/vllm-opt）
├── vllm-src/vllm/v1/core/sched/jitserve/    已集成的 9 个模块
├── vllm-src/vllm/v1/core/sched/scheduler.py 已打补丁（备份 .jitserve.bak）
├── vllm-src/vllm/v1/engine/core.py          已打补丁（SLO metadata 注入）
├── scripts/                                 实验脚本（与工作区同步）
└── bench-results/jitserve/                  请求级 JSONL 与指标结果
```

## 快速开始

### 1. 独立算法包（无需 GPU）

```bash
python -m unittest discover -s tests -v
python scripts/run_self_check.py
python scripts/generate_trace.py --rate 1.0 --count 100 --seed 42
python scripts/run_benchmark.py
```

### 2. WSL 真实集成验证

```bash
wsl -d Ubuntu-22.04 -- bash -lc \
  "/home/jhb/vllm-opt/.venv/bin/python /home/jhb/vllm-opt/scripts/test_vllm_bridge_wsl.py"
# 预期：VLLM_BRIDGE_INTEGRATION_OK
```

### 3. 运行 FCFS / GMAX 对照实验

```bash
wsl -d Ubuntu-22.04 -- bash -lc \
  "bash /home/jhb/vllm-opt/scripts/run_experiments_wsl.sh all"
```

脚本会自动停旧服务、依次以 `JITSERVE_ENABLED=0/1` 启动、跑相同 Poisson 负载、输出 `bench-results/jitserve/*_metrics.json`。

重复实验、消融实验、统计与图表：

```bash
wsl -d Ubuntu-22.04 -- bash -lc "bash /home/jhb/vllm-opt/scripts/run_repeats_wsl.sh fcfs"
wsl -d Ubuntu-22.04 -- bash -lc "bash /home/jhb/vllm-opt/scripts/run_repeats_wsl.sh gmax"
wsl -d Ubuntu-22.04 -- bash -lc "bash /home/jhb/vllm-opt/scripts/run_ablation_wsl.sh"
wsl -d Ubuntu-22.04 -- bash -lc "bash /home/jhb/vllm-opt/scripts/refresh_charts.sh"
```

消融开关：`JITSERVE_NO_FILTER=1` 关闭候选过滤，`JITSERVE_NO_WINDOW=1` 退化为 Priority-only。

手动启动 GMAX 服务：

```bash
JITSERVE_ENABLED=1 JITSERVE_CUTOFF=0.8 \
  /home/jhb/vllm-opt/.venv/bin/vllm serve /home/jhb/huggingface/Qwen3-0.6B \
  --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 8000 \
  --dtype half --max-model-len 2048 --gpu-memory-utilization 0.75 \
  --max-num-seqs 4 --enforce-eager --enable-per-request-metrics
```

## 实现要点

1. **GMAX 只给建议，不改资源管理**：只在 FCFS 队列上重排 WAITING 队首；token budget、KV cache、前缀缓存、分块预填充、抢占全部走 vLLM 原生路径。
2. **动态优先级**：`Priority = Goodput / bw`，deadline 请求的 `bw = t_gen / t_remaining`；latency 请求从 TTFT/TBT 目标推导带宽压力。
3. **分组滑窗**：候选按 prompt 长度排序后滑窗，选择优先级总和最大的窗口，保证同批请求长度接近。
4. **候选过滤**：`Priority >= cutoff × BP`，`JITSERVE_CUTOFF` 可调，关闭后即消融实验。
5. **时钟一致性**：HTTP 请求传相对 `deadline_slack`，EngineCore 注入时转成 `time.monotonic()` deadline，与 scheduler 时钟一致。

## 改动点清单（相对原版 vLLM）

基线：`vllm-project/vllm` v0.35.0，commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`。

| 文件 | 改动 | 性质 |
| --- | --- | --- |
| `vllm/v1/core/sched/scheduler.py` | +27 行：`__init__` 按 `JITSERVE_ENABLED` 初始化 adapter；`schedule()` 在 WAITING 消费前调用 GMAX 重排 | 最小侵入，只改请求顺序 |
| `vllm/v1/engine/core.py` | +17 行：`preprocess_add_request()` 把 `vllm_xargs.jitserve_slo` 注入 `Request`，`deadline_slack` 转单调时钟 deadline | SLO 元数据入口 |
| `vllm/v1/core/sched/jitserve/` | 新增 9 个模块（约 880 行）：config/models/analyzer/tracker/policy/metrics/adapter/bridge | 算法主体 |
| 原生 KV Cache / Token Budget / Prefix Cache / Chunked Prefill / Preemption | **未改动** | 保留原版语义 |

完整逐行差异：`patches/vllm_gmax.patch`（可由 `git apply` 直接应用到基线源码）。应用与回退命令见 `patches/README.md`。

## 与原版 vLLM 的可对比性

这是本项目的核心设计约束：**同一份基线源码，只靠环境变量切换策略**，`JITSERVE_ENABLED=0` 即原版 FCFS 行为，`=1` 启用 GMAX。因此对比是严格可控的：

- 相同模型/权重、dtype、`max_model_len`、GPU 显存比例、并发序列数；
- 相同负载：相同 seed 生成相同 prompt 长度与到达时间序列（已核对两策略 prompt/output token 分布完全一致）；
- 相同 SLO 元数据格式与硬件；
- 唯一变量是调度策略本身。

对照维度：主实验（λ=2.0）、低负载（λ=1.0）、4 组重复（seed 2–4）、消融（Priority-only / 无候选过滤）。原始请求级 JSONL 与指标 JSON 均在 `bench-results/jitserve/`，可用 `scripts/compute_metrics.py` 重算，避免"只给结论不给数据"。

**设计差异（必须明确，非等价复现论文）**：
1. 优先级按用户报告实现为 `goodput / bw`，论文为 `goodput / t_gen`，相差 `t_rem` 因子；
2. goodput 仅计 output tokens，论文 deadline 类含 input+output；
3. 未实现 QRF 在线预测、compound 依赖图、SLO-aware preemption、frame-based 更新；
4. BP 已按论文修正为"第 B 高优先级"（审计发现并修复，见 `docs/audit_report.md`）。

## 实验边界与诚信声明

- 硬件：RTX 5060 Laptop 8GB，模型 Qwen3-0.6B（FP16）。
- 第一版使用启发式时长估算，未实现 QRF 输出长度预测器与 SLO 感知抢占。
- 不宣称论文中的 1.4×–6.3× Goodput 提升；所有数字均来自本地真实实验。
- 小模型下 GPU 执行快，CPU 调度开销占比可能偏高，因此同时记录调度开销与推理指标。

详细结果见 `docs/experiment_report.md`。
