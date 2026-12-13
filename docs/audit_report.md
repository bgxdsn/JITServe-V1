# JITServe-V1 项目审计报告

对照材料：用户提供的《JITServe-V1 项目完整实现报告》+ JITServe 论文（arXiv 2504.20068v3）原文。

审计日期：2026-12-10。审计对象：Windows 工作区算法包、WSL 中 vLLM 0.35.0 源码集成、全部实验脚本与结果。

---

## 一、结论先行

1. 项目**按用户报告的第一版范围实现了主体功能**，并且真实接入了 vLLM V1、跑通了真实推理实验，这在校招项目里属于稀缺的完整度。
2. 但审计发现 **2 个确定性逻辑 bug**（其中一个影响实验结论）、**1 个被高估的模块**、**若干论文创新点缺失**。这些问题此前未被发现，本次已修复 bug，并如实记录缺失项。
3. 项目**达到"强校招项目"水平**，但**不能宣称完整复现 JITServe**。简历写法必须限定在"适配核心调度思想 + 真实工程集成 + 对照实验"，不能写"复现论文 1.4×–6.3×"。

---

## 二、发现的问题（按严重程度）

### 问题 1【严重·已修复】Batch Priority 定义错误

- **论文**：`BP = Priority(r_B)`，即队列里**第 B 高**优先级（B 为 batch size），过滤条件 `Priority(r) ≥ cutoff × BP`。
- **原实现**：`batch_priority_mode` 默认 `max`，`BP = max(priority)`（第 1 高）。
- **影响**：B=4、cutoff=0.8 时，正确 BP 是第 4 高优先级；错误 BP 是最高优先级，阈值被抬高，可能把本应入选的请求过滤掉。这**直接影响 GMAX 的实验数据**。它也是之前消融实验里"关闭候选过滤反而更好"的可能原因之一——不是过滤本身无用，而是 BP 算错导致过滤过严。
- **修复**：`gmax_policy.batch_priority()` 新增 `kth` 模式并按论文设为默认；保留 `max`/`avg` 作为消融模式；新增单测 `test_04b_batch_priority_is_kth_not_max`。BP 修复后已重跑主实验，见实验报告更新版。

### 问题 2【严重·已修复】调度开销从未真正测量

- **用户报告 7.3 节**："必须测量调度开销"，`T_scheduler = T_GMAX + T_native`。
- **原实现**：`vllm_bridge.reorder_waiting_by_gmax()` 里 `selection_overhead_ms` 取的是 `adapter.last_selection.get(..., 0.0)`，而 `last_selection` 只在另一个从未被调用的 `select_for_schedule()` 里赋值。因此**真实链路的开销恒为 0**，实验日志里也从来没有这个字段。
- **影响**：之前"测量了调度开销"的说法不成立。
- **修复**：在 bridge 入口用 `time.perf_counter()` 实测 GMAX 计算耗时，写入 `last_selection` 与返回的 `reorder_stats`；所有 early-return 路径也返回真实开销。桥接测试现在输出 `selection_overhead_ms ≈ 0.10 ms`。限制：该值反映 GMAX 计算本身，不含 vLLM 原生调度部分，且未做跨请求的聚合统计——`docs/experiment_report.md` 已按此口径修正表述。

### 问题 3【中等·如实标注】SLO Tracker 在真实链路中未真正工作

- **用户报告 Level 1 验收**："SLO Tracker 正常工作"。
- **原实现**：真实调度链路只调用 `reorder_waiting_by_gmax()`，它只把 `adapter.tracker.states()`（空 dict）传给 analyzer。四个生命周期钩子 `on_request_arrival/on_first_token/on_token_generated/on_request_finished` 只在独立单测里被调用过，**真实推理中从未触发**。
- **影响**：SLO Tracker 的 TTFT/TBT/Deadline 状态追踪能力没有在真实系统中验证；analyzer 拿不到在线生成进度。真实实验里的 SLO 判定其实是**客户端 benchmark 独立完成的**，与 SLO Tracker 模块无关。
- **本次处理**：在 bridge 中补了最小钩子——首次见到 WAITING 请求时注册 arrival，使 analyzer 能拿到 state。但 TTFT/TBT 的逐 token 回调仍**没有**接入 vLLM 引擎，这是明确的范围限制，已写入报告和简历的"局限"部分，不再宣称"SLO Tracker 在真实链路完整工作"。

### 问题 4【中等·口径问题】Goodput 定义与论文不一致

- **论文**（deadline-sensitive）：goodput = 若在 deadline 前完成，计入 **input + output tokens**，否则 0。
- **本实现**：`goodput_tokens = Σ output_tokens（仅满足 SLO 的请求）`，不含 input tokens。
- **影响**：绝对 Goodput 数值与论文口径不可直接比较；但 FCFS/GMAX 使用同一口径，**对照结论仍然有效**。报告已明确标注"本项目的 Goodput 口径为 output tokens，与论文的 input+output 口径不同"。

### 问题 5【中等·未实现】latency-sensitive 请求未在实验中出现

- 代码层实现了 TTFT/TBT SLO 类型与带宽推导，SLOTracker.evaluate 用 `avg_tbt` 判定；但论文对 latency-sensitive 的 goodput 是 **token 级**判定（`token i` 需在 `TTFT_SLO + i×TBT_SLO` 前完成），本实现是**请求级平均判定**。
- 全部真实实验负载都是 deadline-sensitive，latency 分支**没有真实数据支撑**。简历不应声称验证了 TBT 调度效果。

### 问题 6【轻微·设计简化】每轮重排 vs 论文的 frame-based 调度

- 论文把时间切成长度 `Δ`（约 50 decoding steps / 300ms）的 frame，在 frame 边界统一更新带宽分配与抢占，防止抖动。
- 本实现每个 scheduler step 都重排队首，没有 frame 概念。对 0.6B 小模型影响有限，但与论文机制不同，属于有意的工程简化。

---

## 二·补 Benchmark v2 计时修复（后续审计追加）

在最初的审计之后，进一步发现 benchmark 客户端存在**比普通代码 bug 更严重的实验设计问题**，说明如下，并已修复。

### 问题 7【严重·已修复】Poisson 派发时机与 Deadline 起点不一致

- **原缺陷**：主线程按 Poisson 目标时刻 `sleep` 后 `submit()` 到 `ThreadPoolExecutor`，但 `arrival` 在 worker 内的 `send_request()` 才记录。线程耗尽时任务在执行器内部排队，导致：
  1. 真实 HTTP 派发时刻偏离目标 Poisson 时刻；
  2. 客户端排队时间未被计入 SLO；
  3. FCFS/GMAX 因完成速度不同、worker 空闲时刻不同，实际派发序列产生偏差，破坏对照公平性；
  4. 服务端 Deadline 起点是 EngineCore 收到请求时，客户端起点是 worker 内 arrival，二者不统一。
- **影响**：此前 README 中的 Goodput/SLO 数字只能视为初步结果，不能当作严格验证的优化收益。
- **修复（benchmark v2，已含第二轮 review 修正）**：
  - `scripts/generate_slo_trace.py` 预生成完整确定性 Trace，FCFS/GMAX 读取同一份文件；
  - `scripts/slo_bench_client_v2.py` 用 `asyncio` + `aiohttp` 在**Trace 预定的 `target_perf`** 时刻发出 HTTP，无线程池排队；
  - `target_perf` 是唯一 SLO 起点；`wake_time` 仅记录事件循环唤醒抖动，**不再**用作 SLO 起点（修正了第一版 v2 仍以唤醒时刻计时的缺陷）；
  - `client_scheduling_delay_ms = (dispatch_time - target_perf) × 1000`，`slo_met` 与 E2E 均以 `target_perf` 为起点；
  - Trace 携带 `deadline_budget`，客户端传绝对 `deadline_wall`，服务端 `core.py` 转换为 monotonic 基准，两端起点一致；
  - **服务端排队改用真实 per-request metrics**：解析 `--enable-per-request-metrics` 返回的 `queue_time_ms` / `time_to_first_token_ms` / `generation_time_ms`；原"响应头到首 Token"指标更名为 `response_header_to_first_token_ms`，不再冒充排队时间。
- **重测**：`scripts/rerun_with_v2_wsl.sh` 用同一 Trace 重跑 FCFS/GMAX；结果、Trace 与两份逐请求 JSONL 已作为可核验数据提交到 `experiments/results/v2/`。结论见 `docs/experiment_report.md` 第 0 节。

### 问题 8【已修复】队列重排对部分计算请求的相对位置

- 补充 WSL 真实对象测试 `check_interleaved_precomputed_requests()`：交错排列 WAITING 与 `num_computed_tokens>0` 请求，验证后者的位置与相对顺序不被重排改变；`check_tracker_hook_coverage()` 明确断言真实链路只接入 arrival，其余钩子未接入。

---

## 三、论文创新点逐项核对

| 论文创新点 | 是否落地 | 依据 / 缺失说明 |
| --- | --- | --- |
| GMAX 优先级 `Priority=goodput/t_gen` | 部分 | 按用户报告实现为 `goodput/bw = goodput×t_rem/t_gen`，与论文公式差一个 `t_rem` 因子；用户报告原文即如此，属"遵报告、偏离论文" |
| 候选过滤 `Priority ≥ cutoff×BP` | 是（已修复） | 本次修复为论文定义的第 B 高 BP |
| 按 input length 分组滑窗选 batch | 是 | `gmax_policy._sliding_windows()` + 得分最大窗口 |
| 在线细化 conservatism（随生成放松预留） | 否 | 无 QRF、无周期性重估；输出长度用 `max_tokens` 估计。用户报告明确第一版不做 QRF，符合报告范围 |
| QRF 输出长度上界预测 | 否 | 报告 4.1 明确先用启发式，Level 3 才做 QRF |
| compound request / pattern graph 依赖建模 | 否 | 报告明确第一版"不实现多请求依赖图" |
| SLO-aware preemption（goodput_loss 权衡） | 否 | 沿用 vLLM 原生抢占，报告 P6 为进阶阶段 |
| anti-starvation additive δ | 否 | 未实现；本项目用 `min_bandwidth` 下限避免除零，但不等价于论文的 δ 防饥饿 |
| adaptive cutoff 在线调整 | 否 | cutoff 为固定环境变量，报告说"第一版作为显式参数便于调参" |
| 理论保证 `G_GMAX ≥ 1/8.56 × G_opt`、`O(N log N)` | 否 | 未做理论证明；且因优先级公式与 BP 曾偏离论文，该保证**不适用于本实现**，简历不得引用 |
| Goodput 定义（input+output） | 部分 | 仅 output tokens，见问题 4 |
| Token-level TBT goodput | 否 | 请求级 avg_tbt 判定，见问题 5 |

**统计**：论文 12 项核心机制/创新点中，完整落地 2 项、部分落地 2 项、明确未实现 8 项。未实现项绝大多数是用户报告主动划到第一版范围之外的（QRF/compound/preemption），属于**符合约定的范围裁剪**，但简历不能把它们算作成果。

---

## 四、是否严格按用户报告执行

| 报告要求 | 执行情况 | 偏离与影响 |
| --- | --- | --- |
| P0 环境准备、源码开发 | 完成 | 无 |
| P1 Scheduler 调用链分析 | 完成 | 产出为 `docs/scheduler_integration.md`，含修改点与队列语义 |
| P2 原生 FCFS Baseline | 完成 | 无 |
| P3 JITServe 模块 + 9 项单测 | 完成并扩展 | 49 项单测通过 |
| P4 接入 vLLM V1 | 完成 | 最小侵入，保留了原生资源管理 |
| P5 正确性与稳定性测试 | 部分 | 完成了单请求/多请求/空队列/桥接测试；**未做**长 prompt chunked prefill、prefix cache 命中、KV 紧张抢占、请求取消的专项测试 |
| P6 Preemption 扩展 | 未做 | 报告标注为进阶阶段，符合约定 |
| P7 对照实验与消融 | 完成并有增强 | 含 4 组重复 + 两项消融 |
| 报告 4.3 优先级公式 | 按报告实现 | 但该公式与论文不同（见问题 3 核对表），属报告本身与论文的偏差 |
| 报告 7.3 必须测调度开销 | 原未真正实现，本次修复 | 见问题 2 |
| 报告"Level 1/Level 2 验收" | 大部分达成 | Level 2 的"不同请求到达率实验"未做（仅 λ=2.0），"不同 SLO 配置"未做（仅 slack=4.0） |

**最大偏离**：不是没按报告做，而是**报告本身对论文的简化（优先级公式）被我原样实现，一度被当成"复现论文"**。本次审计明确了这条边界。

---

## 五、校招水平评估

### 优势（真实可展示）

1. **真实源码级集成**：不是外部模拟器，改的是 vLLM 0.35.0 的 Scheduler 和 EngineCore，有可 `git apply` 的 1087 行 patch。这在应届生项目里非常少见。
2. **端到端链路完整**：HTTP `vllm_xargs` → EngineCore → Request → Scheduler → 日志中可见的每轮重排，链路可演示、可验证。
3. **实验有统计意识**：主实验 + 4 组重复 + 2 项消融，用真实请求级 token 时间戳算 Goodput/SLO/TTFT/TBT/P95。
4. **诚实处理负结果**：发现并修复了 BP bug，发现"关过滤反而更好"并解释为小模型环境差异，不掩盖。
5. **双环境交付**：Windows 独立算法包（20 单测）+ WSL 真实集成，代码可审查。

### 不足（面试会被追问）

1. 论文最核心的"不精确信息 + 在线细化"（QRF）完全没做，这是 JITServe 的**标题级创新**。
2. 优先级公式与论文不同（差 `t_rem` 因子），若面试官读过论文会直接发现。
3. 之前调度开销是假的（已修，但聚合统计仍缺）。
4. 只有单一到达率、单一 SLO slack，实验维度偏窄。
5. 方差较大（seed 4 的 FCFS TTFT P50 达 12s），统计说服力有限。
6. Goodput 口径与论文不同。

### 改进优先级

- **P0（面试前必做）**：① 已修 BP 与 overhead；② 在 README/报告/简历里统一口径（output-token goodput、公式与论文的差异、无 QRF），杜绝"复现论文"表述；③ 至少补一组不同到达率（λ=1.0）实验。
- **P1（有精力就做）**：补 chunked-prefill / prefix-cache / KV 紧张的专项正确性测试；实现 request-level 的 TTFT/TBT 引擎回调，让 SLO Tracker 真正接入。
- **P2（时间够再碰）**：最小版 QRF（或先用"已生成 token 外推"的在线细化）作为 Level 3 加分；SLO-aware preemption 的风险收益权衡。

---

## 六、简历项目经历写法

下面给出可直接使用的版本，数字以**4 seed 交替顺序配对的 benchmark v2 汇总**为准（见 `README.md` 实验结果摘要与 `experiments/results/multiseed/summary_multiseed.md`）。措辞刻意规避"复现论文"。

### 项目名称

**JITServe-V1：基于 vLLM V1 的 SLO 感知推理调度优化系统**

### 核心职责

独立负责调度算法设计、vLLM 源码级集成、并发实验框架与性能评估（个人项目 / 2026.09–2026.12）。

### 关键工作

- 基于 vLLM V1 架构适配 SLO-aware 调度思想，实现 Request Analyzer、SLO Tracker 与 GMAX 策略：按剩余生成时间与 Deadline 计算请求带宽需求和优先级，通过候选过滤与按 Prompt 长度滑动窗口选择 Batch。
- 在 vLLM 0.35.0 源码中完成最小侵入集成：修改 Scheduler 的 WAITING 队列选择逻辑与 EngineCore 请求构造，通过 OpenAI `vllm_xargs` 将请求级 SLO 传入引擎；保留原生 Token Budget、KV Cache 分配、Prefix Cache 与抢占机制。
- 设计端到端并发压测框架：Poisson 到达、多类 Prompt/Output 长度混合负载、流式逐 Token 时间戳采集，计算 Goodput、SLO 达成率、TTFT/TBT/P95 等请求级指标。
- 通过环境变量开关实现 FCFS / GMAX / Priority-only / 无候选过滤多策略对照，完成主实验、多组重复与消融实验。

### 可量化成果

- 在 RTX 5060 8GB + Qwen3-0.6B 上，使用严格计时的 trace-driven benchmark（v2：两策略共享同一 Poisson Trace、以 Trace 预定到达为唯一 SLO 起点、服务端排队取真实 per-request `queue_time_ms`、4 seed 交替启动顺序配对、统一预热并要求全部成功、数据采于干净 commit `32787b5`）：GMAX 相比原生 FCFS，SLO 达成率 0.269 → 0.631（**+36.2 个百分点**，4/4 seed 更优），Goodput 1136 → 2816 tokens（**+147.9%**，4/4 seed 更优），Goodput Tokens/s 31.5 → 85.8（**+172.5%**），端到端 TTFT P50 3654 → 505 ms（**-86.2%**），服务端排队 P50 3590 → 436 ms（**-87.9%**）；同时 E2E P95 变差 +14.2%，如实呈现 Goodput 导向调度的尾延迟代价。GMAX 调度开销仅 P50 0.076 ms / P95 0.172 ms，相对收益可忽略；GPU 利用率与功耗两策略接近，收益来自调度顺序而非更多资源。
- 客户端调度延迟 P95 约 2 ms（与 P95 抖动同量级），证明请求在 Trace 目标时刻精确发出、无线程池排队；单轮 GMAX 调度计算开销约 0.1 ms 量级。
- 交付可 `git apply` 的 1087 行源码补丁、49 项单元测试、多张实验图表与完整实验报告。

### 面试亮点（准备好被问的点）

1. **"你改了 vLLM 的哪里，为什么这么改？"** → 讲 Scheduler 的 WAITING 队首重排 + EngineCore 的 SLO 注入；强调只改变请求选择，不动 KV Cache/Token Budget/抢占，讲解如何避免破坏队列语义。
2. **"GMAX 为什么按 Prompt 长度分组？"** → 同 batch 内长度相近可减少 padding/等待、提高 batch 效率；讲 sliding window 选优先级总和最大的组。
3. **"Goodput 和 Throughput 的区别？"** → FCFS 总吞吐有时更高，但更多 token 违反 SLO；Goodput 只算满足 SLO 的 token。
4. **"论文创新点你实现了哪些？"** → 主动说清：实现的是 GMAX 的候选过滤+分组滑窗与端到端集成；QRF 在线预测、compound 依赖图、SLO-aware preemption 属于报告划定的第一版范围之外，**明确没做**，并说明为什么（硬件/时间约束）以及后续怎么做。诚实反而加分。
5. **"实验公平性怎么保证？"** → 相同 seed、相同负载 token 分布（已核对 prompt/output 分布一致）、相同硬件与引擎参数；多组重复并报告方差。
6. **"遇到过什么坑？"** → BP 曾误用最高优先级导致过滤过严，导致消融反常；修复后重跑实验。展示 debug 能力。

### 不写进简历的内容

- 不写"复现 JITServe 论文"或"实现 QRF / SLO-aware preemption / compound request"。
- 不引用论文的 1.4×–6.3× Goodput 提升或 1/8.56 理论保证。
- 不写"SLO Tracker 在真实链路完整工作"或"完整测量了调度开销"。
