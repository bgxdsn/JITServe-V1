# WSL 中执行的操作

补丁已生成：`patches/vllm_gmax.patch`（977 行），包含 `scheduler.py` 的 4 处最小修改和 `jitserve/` 包的 9 个新文件。

在 WSL 源码树中查看/应用：

```bash
cd ~/vllm-opt/vllm-src
git apply --check /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47/patches/vllm_gmax.patch
# 如果需要从干净树重新应用：
git apply /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47/patches/vllm_gmax.patch
```

当前源码树已应用该补丁，备份文件为 `vllm/v1/core/sched/scheduler.py.jitserve.bak`。

## 复制独立模块

```bash
SRC=/mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47
DST=~/vllm-opt/vllm-src/vllm/v1/core/sched/jitserve
mkdir -p "$DST"
cp "$SRC"/jitserve_v1/*.py "$DST"/
```

## 运行工作区测试（Windows 侧已完成）

```bash
cd /mnt/c/Users/13694/WorkBuddy/2026-12-09-22-57-47
python -m unittest discover -s tests -v
python scripts/run_self_check.py
```

## 生成你自己的源码 diff

完成 `scheduler.py` 修改后：

```bash
cd ~/vllm-opt/vllm-src
git diff > "$SRC/patches/vllm_gmax.patch"
```

这样可以把真实补丁带回当前工作区，便于后续审查和交付。

## 验证

```bash
# WSL 中：真实 vLLM 对象桥接测试
/home/jhb/vllm-opt/.venv/bin/python /home/jhb/test_vllm_bridge_wsl.py
# 预期输出：VLLM_BRIDGE_INTEGRATION_OK
```
