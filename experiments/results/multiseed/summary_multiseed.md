# 多 Seed 配对实验结果

配对 seed 数：4（seed [1, 2, 3, 4]；FCFS 与 GMAX 使用同一份 Trace、相同负载、交替启动顺序）

| 指标 | FCFS mean [min, max] | GMAX mean [min, max] | 变化 | seed 一致性 |
| --- | --- | --- | --- | --- |
| SLO 达成率 | 0.2687 [0.1250, 0.4000] | 0.6312 [0.5000, 0.7500] | +36.2 pp | 4/4 seed GMAX 更优 |
| Goodput (tokens) | 1136 [448, 1600] | 2816 [2048, 3392] | +147.9% | 4/4 seed GMAX 更优 |
| Server Queue P50 (ms) | 3589.5 [1271.9, 8668.7] | 435.9 [85.8, 838.3] | -87.9% | 4/4 seed GMAX 更优 |
| Server Queue P95 (ms) | 9221.2 [4384.5, 15930.4] | 8996.8 [4786.0, 19300.0] | -2.4% | 2/4 seed GMAX 更优 |
| E2E P95 (ms) | 12617.0 [9016.0, 18947.6] | 14406.0 [9136.4, 25482.5] | +14.2% | 3/4 seed GMAX 更差 |

## 首 Token、逐 Token 延迟与吞吐

E2E TTFT = 首 Token − Trace 目标到达（含调度+传输+排队+prefill）；Server TTFT = vLLM 引擎内部 TTFT；Response-header→token 为旧口径，仅作对照。

| 指标 | FCFS mean [min, max] | GMAX mean [min, max] | 变化 | seed 一致性 |
| --- | --- | --- | --- | --- |
| E2E TTFT P50 (ms) | 3654.4 [1353.5, 8734.0] | 505.0 [152.6, 900.0] | -86.2% | 4/4 seed GMAX 更优 |
| E2E TTFT P95 (ms) | 9285.6 [4449.2, 16011.4] | 9069.3 [4843.6, 19385.0] | -2.3% | 2/4 seed GMAX 更优 |
| Resp-header->token P95 (ms) | 9282.1 [4445.2, 16007.7] | 9063.4 [4837.6, 19380.0] | -2.4% | 2/4 seed GMAX 更优 |
| Server TTFT P50 (ms) | 39.2 [37.3, 43.0] | 38.3 [35.7, 41.0] | -2.3% | 2/4 seed GMAX 更优 |
| Server TTFT P95 (ms) | 68.9 [64.2, 72.6] | 63.0 [52.5, 77.8] | -8.5% | 3/4 seed GMAX 更优 |
| Client ITL P50 (ms) | 21.4 [20.3, 23.9] | 19.7 [17.6, 21.5] | -7.9% | 3/4 seed GMAX 更优 |
| Client ITL P95 (ms) | 25.5 [22.9, 27.4] | 23.8 [18.9, 27.2] | -6.5% | 2/4 seed GMAX 更优 |
| Server ITL P50 (ms) | 21.4 [20.3, 23.9] | 19.7 [17.6, 21.5] | -7.9% | 3/4 seed GMAX 更优 |
| Server ITL P95 (ms) | 25.5 [22.9, 27.4] | 23.8 [18.9, 27.2] | -6.5% | 2/4 seed GMAX 更优 |
| Output Tokens/s | 165.8 [146.3, 178.1] | 176.5 [165.4, 196.7] | +6.4% | 2/4 seed GMAX 更优 |
| Requests/s | 1.124 [1.027, 1.302] | 1.203 [1.014, 1.446] | +7.0% | 2/4 seed GMAX 更优 |
| Goodput Tokens/s | 31.5 [12.2, 43.0] | 85.8 [51.9, 118.0] | +172.5% | 4/4 seed GMAX 更优 |

## GMAX Scheduler Overhead

候选数 = 参与评分的请求数；重排数 = 实际改变位置的队列槽位数；Overhead = 单次 WAITING 队列选择的墙钟耗时。FCFS 无重排，故仅列 GMAX。

| 指标 | GMAX mean [min, max] |
| --- | --- |
| Candidates P95 | 8.2 [4.2, 14.0] |
| Reordered P50 | 5.0 [3.0, 11.0] |
| Reordered P95 | 7.9 [4.0, 13.8] |
| Overhead P50 (ms) | 0.0760 [0.0567, 0.1216] |
| Overhead P95 (ms) | 0.1720 [0.1432, 0.1890] |
| Overhead Max (ms) | 0.2243 [0.2129, 0.2473] |

## GPU 资源占用（对齐实验时间窗）

| 指标 | FCFS mean [min, max] | GMAX mean [min, max] |
| --- | --- | --- |
| GPU Utilization 均值 (%) | 30.3 [24.6, 33.0] | 32.5 [27.1, 37.0] |
| GPU Utilization P95 (%) | 43.1 [33.8, 48.9] | 45.1 [42.2, 48.8] |
| GPU Memory 均值 (MiB) | 5734 [5734, 5734] | 5740 [5734, 5758] |
| GPU Memory Peak (MiB) | 5734 [5734, 5734] | 5742 [5734, 5768] |
| Power 均值 (W) | 41.6 [39.9, 42.7] | 42.2 [40.7, 44.8] |
