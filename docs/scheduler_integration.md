# 接入 vLLM V1 Scheduler 的说明

## 当前状态：已完成（源码集成在独立 fork 分支）

集成代码位于 **`bgxdsn/vllm` 仓库的 `feature/jitserve-v1-integration` 分支**，基线为 vLLM v0.35.0 的固定 commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`。

```bash
git clone -b feature/jitserve-v1-integration https://github.com/bgxdsn/vllm.git
```

检出后即得到含全部改造的完整 vLLM，可直接与原版逐行对比。分支内容：

- 新增包 `vllm/v1/core/sched/jitserve/`（9 个模块）
- `vllm/v1/core/sched/scheduler.py`：在原生分配前重排 WAITING 窗口（槽位交换语义）
- `vllm/v1/engine/core.py`：从 `vllm_xargs` 读取请求级 SLO，统一 Deadline 时钟起点
- 分支根目录 `JITSERVE_README.md` 说明开关与 scope

`patches/vllm_gmax.patch` 为等价的独立补丁（由 `git diff 4cc0dd4 HEAD` 生成），供不检出完整仓库时审阅；已验证可应用于干净基线并通过编译。

环境变量：`JITSERVE_ENABLED=1` 开启，`0` 或不设置为原生 FCFS；`JITSERVE_CUTOFF` 控制候选阈值；`JITSERVE_NO_FILTER=1` 关闭候选过滤；`JITSERVE_NO_WINDOW=1` 退化为 Priority-only。

## SLO metadata 传递与 Deadline 时钟统一

客户端通过 OpenAI 兼容字段传 SLO。**推荐使用绝对 wall-clock deadline**（`deadline_wall`），保证客户端与服务端计时起点完全一致：

```json
{
  "vllm_xargs": {
    "jitserve_slo": "{\"slo_type\": \"deadline\", \"deadline_wall\": 1765300000.5, \"deadline_budget\": 4.0}"
  }
}
```

链路：

1. `CompletionRequest.build_params()` 把 `vllm_xargs` 放入 `SamplingParams.extra_args`。
2. `EngineCore.preprocess_add_request()` 构造 `Request` 后读取 `extra_args["jitserve_slo"]`。
3. 若存在 `deadline_wall`，转换为 scheduler 的单调时钟：`deadline = time.monotonic() + (deadline_wall - time.time())`。这样服务端 deadline 与客户端 Trace 预定的到达时刻共享同一起点。
4. 兼容旧字段 `deadline_slack`（从服务端收到请求起算），仅在未提供 `deadline_wall` 时使用。
5. `request.jitserve_slo` 由 GMAX 桥接层 `request_to_info()` 读取，参与每轮优先级计算。

## 队列重排语义

`reorder_waiting_by_gmax()` 采用与 vLLM 原生 `_reorder_waiting_by_cached_prefix` 一致的**槽位交换**语义：

- 只取队列队首连续窗口内的请求；
- 窗口内只有 `status == WAITING` 且 `num_computed_tokens == 0` 的请求参与排序；
- 重排结果写回**同一批槽位**，已部分计算或非 WAITING 的请求位置绝对不变；
- 不可重排的请求不会被越过，避免破坏其恢复顺序。

该语义由 `scripts/check_vllm_bridge_wsl.py` 的 `check_interleaved_precomputed_requests()` 验证。

下面的原始接入契约保留作为设计依据。

## 0. 前置条件

WSL 中已确认：

```bash
~/vllm-opt/vllm-src/vllm/v1/core/sched/scheduler.py 存在
~/vllm-opt/.venv/bin/python 可用
vllm.__version__ == 0.35.0
Qwen3-0.6B 可正常推理
```

## 1. 复制模块到 vLLM 源码树

在 WSL 中执行：

```bash
SRC=/mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47
DST=~/vllm-opt/vllm-src/vllm/v1/core/sched/jitserve
mkdir -p "$DST"
cp "$SRC"/jitserve_v1/*.py "$DST"/
```

复制后包路径为：

```text
vllm.v1.core.sched.jitserve
```

模块内部使用相对导入，因此可以正常工作。

## 2. 在 scheduler.py 中导入

```python
from vllm.v1.core.sched.jitserve import (
    GMaxConfig,
    JITServeSchedulerAdapter,
    RequestInfo,
    SLOType,
)
```

注意：不要直接导入 Windows 路径；必须使用复制到源码树后的包路径。

## 3. 在 Scheduler.__init__ 中初始化

```python
self.jitserve_enabled = True
self.jitserve = JITServeSchedulerAdapter(
    GMaxConfig(
        enabled=self.jitserve_enabled,
        batch_size=self.scheduler_config.max_num_seqs,
    )
)
```

建议通过环境变量或启动参数控制 `enabled`，便于 FCFS / GMAX 对照实验。

## 4. 在 schedule() 中接入选择建议

伪代码：

```python
def schedule(self, *args, **kwargs):
    # 1. 原生 RUNNING 调度保持不变
    # 2. 取得 WAITING 候选请求的 RequestInfo 视图
    waiting_views = self._build_jitserve_views(self.waiting)

    # 3. GMAX 只给出选择建议
    suggested = self.jitserve.select_for_schedule(
        waiting_views,
        now=time.perf_counter(),
    )
    suggested_ids = {request.request_id for request in suggested}

    # 4. 把建议映射回原生队列对象
    #    关键：不要破坏 RequestQueue 的 peek/pop 语义。
    #    建议先只重排候选队列，或逐轮按 suggested_ids 顺序尝试。
    ordered_waiting = self._reorder_waiting_by_ids(
        self.waiting,
        suggested_ids,
    )

    # 5. 后续 allocate_slots / KV Cache / Token Budget / 抢占全部保持原生逻辑
```

## 5. 必须保留的原生逻辑

第一版不要改：

- `allocate_slots()`
- KV Cache Manager
- Prefix Cache 命中与重排
- Chunked Prefill
- Token Budget
- `SchedulerOutput`
- 原生 Preemption

GMAX 选中的请求不一定全部能在本轮调度成功。如果 KV Cache 不足，仍由 vLLM 原生拒绝或抢占。

## 6. 需要你在源码中确认的四个问题

`docs/scheduler_integration.md` 无法替你读取真实 `scheduler.py`，因此接入前必须确认：

1. `RequestQueue` 是否支持按请求 ID 安全重排而不改变所有权语义。
2. GMAX 建议请求无法分配 KV Cache 时，是否继续尝试剩余候选。
3. `_reorder_waiting_by_cached_prefix()` 与 GMAX 重排的先后顺序。
4. Prefix Cache、异步 KV Connector、Speculative Decoding 路径是否需要临时关闭。

建议第一轮最小验证先关闭 Speculative Decoding 和异步 KV Connector。

## 7. 验收清单

```bash
# Windows 侧或 WSL 挂载路径下运行工作区单测
cd /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47
python -m unittest discover -s tests -v

# WSL 中验证模块已复制进 vLLM 源码树
source ~/vllm-opt/.venv/bin/activate
python -c "from vllm.v1.core.sched.jitserve import GMaxPolicy; print('import ok')"
```

然后启动 API Server，分别以 `enabled=False` 和 `enabled=True` 跑同一份 trace，确认：

- 请求不丢失、不重复；
- 单请求、多请求、长 Prompt、KV 紧张路径正常；
- 请求级 JSONL 中记录 TTFT、TBT、Deadline、SLO；
- `selection_overhead_ms` 与 GPU 推理时间分开统计。
