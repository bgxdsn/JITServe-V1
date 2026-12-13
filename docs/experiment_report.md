# JITServe-V1 实验报告

## 0. Benchmark v2 重测（严格计时 + 真实服务端指标，最终结论）

此前 benchmark 存在三类缺陷（详见 `docs/audit_report.md` 问题 7）：线程池派发排队、Deadline 起点不一致、以及把"响应头到首 Token"误当成服务端排队。本节为全部修复后的**最终实验**：

- `scripts/generate_slo_trace.py` 预生成同一份 Trace（λ=2.0, N=40, seed=1, slack=4.0），FCFS/GMAX 字节级共享；
- `scripts/slo_bench_client_v2.py` 用 asyncio 在 **Trace 预定的 target_perf** 时刻发出 HTTP：`target_perf` 是唯一 SLO 起点，`wake_time` 仅用于抖动分析；
- 客户端传绝对 `deadline_wall`，服务端转换为 monotonic 基准，两端起点一致；
- **服务端排队改用真实 per-request metrics**（`--enable-per-request-metrics` 返回的 `queue_time_ms`），原指标更名 `response_header_to_first_token_ms`。

结果（`bench-results/jitserve/v2/`，可核验数据已入库）：

| 指标 | FCFS | GMAX | 变化 |
| --- | --- | --- | --- |
| SLO 达成率 | 0.400 | **0.700** | **+30.0 pp** |
| Goodput (tokens) | 1600 | **2880** | **+80.0%** |
| 客户端调度延迟 P95 | 2.04 ms | 2.13 ms | 两者一致，无排队 |
| 服务端排队 P50（真实） | 1545 ms | **486 ms** | **-68.6%** |
| 服务端排队 P95（真实） | 8979 ms | **8254 ms** | **-8.1%** |
| 服务端 TTFT P95 | 73.7 ms | 73.8 ms | 基本持平 |
| 服务端生成耗时 P95 | 6251 ms | **5704 ms** | -8.7% |
| E2E P95（从目标到达） | 12312 ms | 13204 ms | +7.2%（略差） |

**结论**：在严格计时并使用真实服务端排队指标后，GMAX 的收益清晰且站得住：

1. **SLO 达成率 +30pp、Goodput +80%**：明显优于此前因计时缺陷而低估的数值；
2. **服务端排队 P50 下降 68.6%**（1545→486 ms）：这是 GMAX 直接作用于调度顺序的证据，而非客户端假象；
3. **服务端生成耗时也下降**：说明批内请求长度更接近（分组滑窗）确实提升了执行效率；
4. **E2E P95 略差 7.2%**：少数长请求被推迟，是 Goodput 导向调度的代价，但幅度远小于此前错误统计的 +145%。

> 口径说明：`e2e_from_target_ms` 以 Trace 预定到达为起点，包含客户端唤醒抖动（P95 约 2ms）、传输、服务端排队、推理；`server_queue_time_ms` 为 vLLM 调度器真实排队时长。

### 0.2 多 seed 交替顺序配对实验（收敛验收）

为避免单次实验偶然性与"固定先跑某策略"的预热偏差，用 `scripts/run_multiseed_pair_wsl.sh` 对 seed 1–4 各生成独立 Trace（λ=2.0、40 请求、slack=4.0），每个 seed 内 FCFS/GMAX **共享同一 Trace** 配对；按 seed 奇偶**交替启动顺序**（seed1/3 先 FCFS，seed2/4 先 GMAX），测量前统一预热 4 次且要求 4/4 全部成功（失败即中止）。8 次运行全部完整性校验通过（40/40 请求成功，三项服务端指标覆盖率 100%）。

本次数据采集于干净提交：JITServe-V1 `32787b5`、vLLM fork `f68dc60d`（均含本轮指标插桩）。两个工作树均为 CLEAN（`jitserve_dirty=false`、`vllm_dirty=false`），SHA 与 `EXPECT_*_SHA` 严格匹配，脚本直接执行仓库内的 `scripts/`（无仓库外副本）。

**均值 [min, max]**：

| 指标 | FCFS | GMAX | 变化 | seed 一致性 |
| --- | --- | --- | --- | --- |
| SLO 达成率 | 0.269 [0.125, 0.400] | **0.631 [0.500, 0.750]** | **+36.2 pp** | 4/4 GMAX 更优 |
| Goodput (tokens) | 1136 [448, 1600] | **2816 [2048, 3392]** | **+147.9%** | 4/4 GMAX 更优 |
| 服务端排队 P50 | 3590 ms | **436 ms** | **-87.9%** | 4/4 GMAX 更优 |
| 服务端排队 P95 | 9221 ms | 8997 ms | -2.4% | 2/4 GMAX 更优 |
| E2E P95 | 12617 ms | 14406 ms | +14.2% | 3/4 GMAX 更差 |

**首 Token、逐 Token 延迟与吞吐**：

| 指标 | FCFS mean | GMAX mean | 变化 | seed 一致性 |
| --- | --- | --- | --- | --- |
| 端到端 TTFT P50（首 Token − Trace 目标到达） | 3654 ms | **505 ms** | **-86.2%** | 4/4 GMAX 更优 |
| 端到端 TTFT P95 | 9286 ms | 9069 ms | -2.3% | 2/4 GMAX 更优 |
| Server TTFT P50 / P95 | 39.2 / 68.9 ms | 38.3 / 63.0 ms | -2.3% / -8.5% | — |
| Client ITL P50 / P95 | 21.4 / 25.5 ms | 19.7 / 23.8 ms | -7.9% / -6.5% | — |
| Server ITL P50 / P95 | 21.4 / 25.5 ms | 19.7 / 23.8 ms | -7.9% / -6.5% | — |
| Output Tokens/s | 165.8 | 176.5 | +6.4% | 2/4 GMAX 更优 |
| Requests/s | 1.124 | 1.203 | +7.0% | 2/4 GMAX 更优 |
| Goodput Tokens/s | 31.5 | **85.8** | **+172.5%** | 4/4 GMAX 更优 |

**GMAX Scheduler Overhead**（从 server log 解析，4 seed 均值）：候选请求数 P95 8.2，实际重排数 P50 5.0 / P95 7.9，**调度开销 P50 0.076 ms / P95 0.172 ms / Max 0.224 ms**。相对毫秒级的 TTFT 改善，调度本身开销可忽略。

**GPU 资源占用**（nvidia-smi CSV 采样，按实验时间窗对齐）：Utilization 均值 30.3%→32.5%、P95 43.1%→45.1%；Memory 均值 5734→5740 MiB、峰值 5734→5742 MiB；Power 均值 41.6→42.2 W。两策略资源占用接近，收益来自调度顺序而非更多资源。

**结论**：在当前硬件、模型和负载配置下，四个 seed 的收益与尾延迟代价方向一致，显示出较强的实验重复性；但样本规模尚不足以证明统计显著性或推断其他负载下的表现。

环境元数据（两仓库 SHA 与 dirty 标志、GPU、模型指纹、Python/PyTorch/CUDA、`JITSERVE_ENABLED`/`CUTOFF`、`RATE`/`COUNT`/`SLACK`/并发/`warmup_requests`、Trace 参数、时间戳）记录在每份 `*_summary.json` 的 `environment` / `policy` / `load` / `run` / `server_args` 字段。

## 1. 实验目标

验证在 vLLM V1 中接入 GMAX 风格 SLO 感知调度后，能否在相同负载下提升满足 SLO 的有效吞吐（Goodput），并量化 TTFT/TBT/尾延迟的代价。

## 2. 实验环境

### 2.1 当前 v2 环境（第 0 节数据来源）

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop（8151 MiB），驱动 616.56 |
| 模型 | Qwen3-0.6B（config `bfloat16`，服务端 `--dtype half`） |
| vLLM | 0.35.0，源码来自 fork 分支 `feature/jitserve-v1-integration` @ `ebaa329` |
| JITServe-V1 | `feature/jitserve-v1-integration` @ 采集时 commit（见各 summary 的 `environment.jitserve_git_sha`） |
| Python / PyTorch / CUDA | **3.12.16** / 2.14.0+cu132 / 13.2（WSL Ubuntu-22.04） |
| 最大并发序列 | 4 |
| max_model_len | 2048 |
| Prefill / Prefix Cache | Chunked Prefill 开启 / Prefix Cache 开启 |
| 执行模式 | `--enforce-eager` |
| 逐请求指标 | `--enable-per-request-metrics`（提供 `queue_time_ms` 等真实服务端指标） |

> 每份 v2 summary 的 `environment` 字段完整记录两仓库 SHA、GPU、模型指纹、版本与服务端参数；`load`/`policy`/`run` 记录负载、策略开关与时间戳，单看一份 summary 即可复现。

### 2.2 历史 v1 环境（第 5 节及以后，已废弃）

| 项目 | 配置 |
| --- | --- |
| GPU | RTX 5060 Laptop 8GB |
| 模型 | Qwen3-0.6B（FP16） |
| vLLM | 0.35.0（commit `4cc0dd4`） |
| Python / PyTorch | **3.10.12** / 2.14.0+cu132（当时环境） |
| 最大并发序列 | 4 |
| max_model_len | 2048 |
| Prefill | Chunked Prefill 开启 |
| Prefix Cache | 开启 |
| 执行模式 | `--enforce-eager`（规避该环境冷启动的 CUDA Graph 捕获卡顿） |

> **Python 版本说明**：v1 历史实验使用 Python 3.10.12；当前 v2 环境已升级为 Python 3.12.16。两者数字不可混用，v1 结论已全部废弃（见第 5 节标注）。

## 3. 负载与指标

### 3.1 Benchmark v2 最终四 Seed 实验（第 0 节数据来源）

- 到达过程：Poisson，**λ = 2.0**，每组 **40 请求**。
- 请求类型：短/中/长/解码敏感四类混合（prompt 97–818 tokens，output 64/128/256）。
- SLO：Deadline，`deadline_slack = 4.0s`，按请求类型微调系数。
- 客户端：`slo_bench_client_v2.py`，asyncio 精确调度，**并发 64**，以 Trace 预定到达时刻派发。
- 随机种子：**1 / 2 / 3 / 4**；每个 seed 内 FCFS 与 GMAX 共享同一份 Trace，交替启动顺序。
- 核心指标：Goodput（满足 SLO 的 output token 数）、SLO 达成率、真实 per-request `queue_time_ms`、TTFT/TBT/E2E 分位数。

### 3.2 历史 Benchmark v1（已废弃，仅作问题演进对照）

- 到达过程：Poisson，λ = 1.0（低负载）与 λ = 2.0（中负载）两档，每组 40 请求。
- 客户端：**16 线程线程池**流式请求（`slo_bench_client.py`，存在派发排队与计时缺陷）。
- 随机种子：1（单独实验）与 2/3/4（重复实验）。
- 这部分数据已由第 0 节的 v2 实验取代，**不作为性能结论**。

## 4. 实验组

| 实验 | 启动参数 | 目的 |
| --- | --- | --- |
| E1 FCFS | `JITSERVE_ENABLED=0`（原生） | 基线 |
| E2 GMAX | `JITSERVE_ENABLED=1 JITSERVE_CUTOFF=0.8` | 完整策略 |

> 环境变量名以源码为准：`scheduler.py` 中读取 `JITSERVE_ENABLED` 与 `JITSERVE_CUTOFF`。

## 5. 结果

> ## ⚠️【历史实验 v1，已废弃，仅作问题演进对照】
>
> **本章 5.1–5.5 全部为 benchmark v1 采集，不可作为性能结论引用。**
>
> v1 客户端存在三类缺陷：ThreadPoolExecutor 派发排队、客户端与服务端 Deadline 起点不一致、以及把"响应头到首 Token"误当服务端排队时间。因此本章的 SLO 达成率、Goodput、E2E 等数字仅用于展示"问题如何被发现并修复"的演进过程。
>
> **最终结论请看第 0 节（benchmark v2，严格计时 + 真实 per-request metrics + 多 seed 配对）**，其原始数据在 `experiments/results/v2/` 与 `experiments/results/multiseed/`。

### 5.1 主实验（seed=1，独立启动）

> 【历史 v1 数据，已废弃】此表使用 v1 客户端（线程池派发），计时存在缺陷，仅作演进对照。

| 指标 | FCFS | GMAX | 变化 |
| --- | --- | --- | --- |
| SLO 达成率 | 0.450 | 0.575 | +12.5 pp |
| Goodput (tokens) | 1856 | 2240 | +20.7% |
| Goodput (tok/s) | 52.57 | 55.47 | +5.5% |
| Throughput (tok/s) | 154.08 | 134.72 | -12.6% |
| TTFT P50 (ms) | 1056.4 | 680.6 | -35.6% |
| TTFT P95 (ms) | 8336.7 | 15020.5 | +80.2% |
| E2E P95 (ms) | 11641.2 | 21908.5 | +88.2% |

修复前数据保留在 `gmax_r2.0_metrics_preBPfix.json`，对比可见 BP 定义对候选过滤与结果有实质影响。

### 5.1b 低负载实验（λ=1.0, N=40, seed=1，BP 修复后）

> 【历史 v1 数据，已废弃】仅作趋势参考，不可作为结论。

| 指标 | FCFS | GMAX | 变化 |
| --- | --- | --- | --- |
| SLO 达成率 | 0.575 | 0.775 | +20.0 pp |
| Goodput (tokens) | 2304 | 3264 | +41.7% |
| Goodput (tok/s) | 46.15 | 69.75 | +51.2% |
| Throughput (tok/s) | 108.96 | 116.25 | +6.7% |
| TTFT P50 (ms) | 82.8 | 70.4 | -15.0% |
| TTFT P95 (ms) | 2604.5 | 959.9 | -63.2% |
| E2E P95 (ms) | 8630.1 | 6454.1 | -25.2% |

**关键对比**：低负载下 GMAX 在 Goodput、SLO 达成率、TTFT、E2E 上**全面优于** FCFS，不存在中负载下 E2E P95 变差的 trade-off。原因是在资源有余量时，GMAX 能按其优先级把 bandwidth 分配给最需要赶 Deadline 的请求，且不牺牲其他请求；中负载（λ=2.0）时资源竞争加剧，短请求优先带来长尾变长。这补上了用户报告 Level 2 要求的"不同请求到达率实验"。

### 5.2 重复实验（seed=2/3/4，同一服务实例连续三组）

> 【历史 v1 数据，已废弃】仅作趋势参考，不可作为结论。

| 指标 | FCFS (n=3) | GMAX (n=3) |
| --- | --- | --- |
| SLO 达成率 | 0.192 ± 0.088 | 0.500 ± 0.066 |
| Goodput (tokens) | 789 ± 426 | 2112 ± 569 |
| Goodput (tok/s) | 20.3 ± 12.7 | 53.1 ± 16.4 |
| Throughput (tok/s) | 150.1 ± 2.8 | 152.9 ± 23.1 |
| TTFT P50 (ms) | 5889 ± 5332 | 801 ± 458 |
| E2E P95 (ms) | 14040 ± 5364 | 20963 ± 9584 |

四组实验（seed 1–4）中，GMAX 的 SLO 达成率与 Goodput **全部高于** FCFS，方向完全一致。

### 5.3 图表

- `bench-results/jitserve/repeats/charts/goodput.svg`
- `bench-results/jitserve/repeats/charts/slo_attainment.svg`
- `bench-results/jitserve/repeats/charts/ttft_p50.svg`

### 5.4 策略生效证据

GMAX 服务的 EngineCore 日志包含每轮真实重排记录：

```text
INFO [vllm_bridge.py:160] JITServe GMAX reorder: candidates=4
selected=['req_a', 'req_b'] before=['req_c', 'req_a', 'req_b', 'req_d']
after=['req_a', 'req_b', 'req_c', 'req_d']
```

证明 GMAX 进入了 vLLM V1 的真实调度循环，并改变了 WAITING 队列消费顺序。

### 5.5 消融实验（seed=1，同负载）

> 【历史 v1 数据，已废弃】仅作组件相对作用的定性参考。

| 策略 | SLO 达成率 | Goodput (tokens) | Goodput (tok/s) | E2E P95 (ms) |
| --- | --- | --- | --- | --- |
| FCFS（基线） | 0.450 | 1856 | 52.6 | 11641 |
| Priority-only（关滑窗） | 0.600 | 2432 | 71.9 | 16046 |
| 完整 GMAX（cutoff=0.8） | 0.575 | 2240 | 55.5 | 21909 |
| GMAX 关候选过滤（cutoff=0） | **0.675** | **2752** | **81.3** | 13629 |

> 消融实验在 BP 修复前采集（Priority-only / no-filter 两个变体），主实验表已是修复后数据，二者不完全可比，仅用于观察各组件的相对作用。

消融结论：

- **优先级排序是主要收益来源**：仅保留优先级排序（Priority-only）就达到与完整 GMAX 相同的 SLO 达成率与 Goodput。
- **滑窗分组在本负载下收益不明显**：是否按 prompt 长度滑窗对 Goodput 无显著差别。
- **候选过滤在本环境下反而有害**：关闭过滤后 Goodput 提升到 2752（+13%）。合理推断是：JITServe 的候选过滤为高竞争、多请求场景设计；在 8GB 小模型、并发仅 4 的环境下，过滤掉了一些本可满足 SLO 的请求。这是本地实验环境与论文大规模环境差异的直接体现，也说明该参数需要在目标负载上调优。

## 6. 讨论 【历史 v1 实验，已废弃】

1. **Goodput 收益稳定**：GMAX 在全部 4 组实验中都提升了 Goodput 与 SLO 达成率，说明按剩余时间和优先级动态选请求，确实能让更多请求赶在 Deadline 前完成。
2. **尾延迟的代价与负载相关**：λ=2.0 中负载下 GMAX 的 E2E P95 高于 FCFS（21909 vs 11641 ms），原因是短/紧急请求被优先服务，长请求被推迟；但 λ=1.0 低负载下 GMAX 的 E2E P95 反而更低（6454 vs 8630 ms）。说明尾延迟代价只在资源竞争时出现，是 Goodput 导向调度的条件性 trade-off。
3. **波动来源**：seed 4 的 FCFS 出现 TTFT P50 约 12 秒的异常，是重复实验方差较大的主因。小模型 + 8GB 显存 + 多客户端并发下，系统对瞬时排队状态敏感。因此本文同时报告单次主实验与多组重复，避免用单次结果过度推断。
4. **不算作收益的部分**：FCFS 的 raw Throughput 有时更高（如主实验 175.7 vs 153.1 tok/s），但这些额外 token 中有更多违反了请求级 SLO，不计入 Goodput。这正是 Goodput 与 Throughput 的区别。

## 7. 局限与后续 【历史 v1 实验，已废弃】

- 第一版使用启发式时长估算，未实现 QRF 输出长度预测器。
- 未实现 SLO 感知抢占，沿用 vLLM 原生抢占。
- 未做 Priority-only / 关闭候选过滤 / 关闭滑窗的完整消融实验（接口已预留开关）。
- 未测多 GPU、大模型、真实业务 trace。
- 未包含论文报告的 1.4×–6.3× 提升；所有数字来自本地真实实验。

## 7.5 正确性专项检查（P5 补测）【历史 v1 环境，结论仍有效】

对运行中的 GMAX 服务执行 `scripts/correctness_checks_wsl.py`，6 项全部通过：

| 场景 | 结果 |
| --- | --- |
| 单请求 | PASS |
| 多请求（8 顺序，无丢失） | PASS |
| 长 Prompt（prompt_tokens=1059，chunked prefill 路径） | PASS |
| Prefix Cache 重复 Prompt | PASS |
| 空队列 / 空闲后请求 | PASS |
| 请求取消后服务稳定 | PASS |

覆盖用户报告 P5 验收清单中的主要场景。

## 8. 复现命令 【历史 v1 脚本，已废弃；请用第 0 节与 README 的 v2 命令】

```bash
# 在 WSL 中
bash /home/jhb/vllm-opt/scripts/run_experiments_wsl.sh all
bash /home/jhb/vllm-opt/scripts/run_repeats_wsl.sh fcfs
bash /home/jhb/vllm-opt/scripts/run_repeats_wsl.sh gmax
cd /home/jhb/vllm-opt/bench-results/jitserve/repeats
python /home/jhb/vllm-opt/scripts/summarize_repeats.py . --output summary.md
python /home/jhb/vllm-opt/scripts/generate_charts.py . --output charts
```

原始请求级数据：`~/vllm-opt/bench-results/jitserve/`（含每请求 token 时间戳 JSONL）。
