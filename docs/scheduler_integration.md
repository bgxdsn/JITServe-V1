# 接入 vLLM V1 Scheduler 的说明

## 当前状态：已完成

已在 WSL 的 `/home/jhb/vllm-opt/vllm-src`（vLLM v0.35.0，commit `4cc0dd4`）上完成真实接入：

- 新增包 `vllm/v1/core/sched/jitserve/`（9 个模块，从当前工作区复制）
- `scheduler.py` 4 处最小侵入修改（备份为 `scheduler.py.jitserve.bak`）
- `engine/core.py` 2 处修改：SLO metadata 从 `vllm_xargs` 注入到 Request（备份为 `core.py.jitserve.bak`）
- 完整 patch 已导出到 `patches/vllm_gmax.patch`（1022 行，11 文件）
- 编译检查、import 检查、真实 vLLM 对象桥接测试、HTTP 端到端实验均通过

环境变量控制：`JITSERVE_ENABLED=1` 开启，`0` 或不设置为原生 FCFS；`JITSERVE_CUTOFF` 控制候选阈值。

## SLO metadata 传递链路

客户端通过 OpenAI 兼容字段传 SLO：

```json
{
  "vllm_xargs": {
    "jitserve_slo": "{\"slo_type\": \"deadline\", \"deadline_slack\": 4.0}"
  }
}
```

链路：

1. `CompletionRequest.build_params()` 把 `vllm_xargs` 放入 `SamplingParams.extra_args`。
2. `EngineCore.preprocess_add_request()` 构造 `Request` 后，读取 `extra_args["jitserve_slo"]` JSON 字符串。
3. `deadline_slack` 被转换为 `time.monotonic() + slack`，与 scheduler 时钟一致。
4. `request.jitserve_slo` 被 GMAX 桥接层的 `request_to_info()` 读取，参与每轮优先级计算。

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
