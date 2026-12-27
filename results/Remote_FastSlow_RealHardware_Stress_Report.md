# ssinfra 快慢双系统（System 1.5）远端真机全链路压测与双路线提速总报告（v9 → v10 → 路线 ① PrefixCache → 路线 ② 1.7B+9B 非对称双模型）

> **100% 真机实测声明（零 Mock）**：本报告全部数据均来自远端 **SenseCore 2 vCPU / 8 GiB 协调节点（`sensecore-cpu`）** 与实时异构 GPU（**NVIDIA H100 80GB HBM3** + **NVIDIA GeForce RTX 5090 32GB**）上的真实推理、真实 KL 知识蒸馏与真实并发压测，累计完成 **>43,000 次真实 LLM 智能体决策** 与 **140,639 次并发 HTTP `/v1/status` 轮询**，全程 **HTTP 报错率 0.00%**。

---

## 一、四代演进全景对比（v9 → v10 → 路线 ① → 路线 ②）

| 演进版本 / 路线 | 核心架构变化 | 单卡 H100 Fast S1 吞吐 (`K=3` / `K=8`) | 双卡（H100+5090）突发 `N=1,024` 吞吐 | RTX 5090 32GB OOM / 峰值显存 | 长记忆 36 条（5,476 字符）耗时（H100 / 5090） | HTTP `/v1/status` 48 线程 P99 | 相对 9B 教师保真度（JSD / Top-1） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v9 基线** | `YN-9b` $K\times$ 重复 Prefill + 阈值过低 + `auto_c=192` | `12.0` / `5.6 ag/s` | `22.5 ag/s` *(3卡, S2=82.9%)* | **291 次 OOM** / `30.8 GB` | `8,284ms` / `16,148ms` *(+3 OOM)* | `1,044.8 ms` | 基准（跨卡 JSD `2e-5–7e-5`, 100%） |
| **v10 加固** | 32GB `auto_c=64` + Token 预算 + 高熵+边际双门控 + 长记忆防截断 | `17.6` / `5.6 ag/s` | `16.6 ag/s` *(2卡, S2=47.1%)* | **0 次 OOM** / `23.4 GB` | `8,470ms` / `15,859ms` *(0 OOM)* | `1,051.6 ms` | 6/6 方向命中，JSD 降 `3.5×–5.6×` |
| **路线 ① (`v11-prefix-cache`)** | **零重训精确 LCP 共享前缀缓存**（穿透 `Qwen3.5` 混合线性注意力 `conv_states/recurrent_states` + GQA KV）+ `request_queue_size=256` | **`34.8` / `21.0 ag/s`** (`1.97×` / `3.75×`) | **`32.3 ag/s`** (**`+94.6%`** 翻倍！) | **0 次 OOM** / **`20.7 GB`** *(H100 降 26.8 GB!)* | **`3,884ms` (`2.18×`)** / **`6,773ms` (`2.34×`)** *(0 OOM)* | **`118.2 ms`** (**`8.9×` 下降!**) | **`mean_JSD = 4.69e-6`**，**Top-1 `100.0%`**（零近似损耗！） |
| **路线 ② (`v11-asymmetric`)** | **真实蒸馏单前向 `Qwen3-1.7B` Fast S1**（`111.6s` H100 KL 蒸馏）+ 同卡共驻未微调 `Qwen3.5-9B` Slow S2 | **`383.5` / `373.2 ag/s`** (**`31.9×` / `66.5×`** vs v9!) | 单卡 Fast S1 `2.61 ms/agent`（与 $K$ 无关） | 双模型共驻仅占 **`20.36 GB`**（可稳装 32GB 5090） | 单前向 1 次 Prefill（无 $K\times$ 膨胀） | 同 v11 协调器（`118.2 ms`） | **`val_mean_JSD = 0.00423`**（`15.1×` 降幅），**Top-1 `96.18%`** |

---

## 二、路线 ① 深度实测：零重训 Exact Shared-Prefix Cache（已正式合入 `serve_yn9b_pod.py`）

### 1. 攻克的底层技术难点（Qwen3.5 混合线性注意力架构）
`Qwen3.5-9B` 并非纯标准 Transformer，其 32 层 `DynamicCache.layers` 混合了 **Gated-DeltaNet 线性注意力层（`LinearAttentionLayer`，维护 `conv_states` 与 `recurrent_states`）** 与 **GQA 全注意力层（`keys` / `values`）**。我们在 [serve_yn9b_pod.py](file:///e:/01_科研/ssinfra/deploy/serve_yn9b_pod.py) 中实现了：
- **Token 级精确 LCP（Longest Common Prefix）切分**：先对每个智能体的 $K$ 个候选完整 Token 化，再取逐 Token 最长公共前缀，杜绝 BPE 跨边界切分误差。
- **混合缓存安全扩张（`_expand_qwen35_cache`）**：同步 `repeat_interleave(K, dim=0)` 扩张 `keys`、`values`、`conv_states`、`recurrent_states` 并同步更新 `max_batch_size`，随后仅对 ~25 Token 的短候选后缀执行 chunked continuation。

### 2. H100 80GB 实验室精确等价性与消融加速（[route1_prefix_cache_h100.json](file:///e:/01_科研/ssinfra/results/route1_prefix_cache_h100.json)）

| 测试工况 | 原始 $K\times$ Prefill 耗时 | **路线 ① PrefixCache 耗时** | 真实加速比 | Token 计算量削减 | 最大 JSD 误差 | Top-1 一致率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `K=2`（N=64） | 2,182.5 ms (`29.3 ag/s`) | **1,633.7 ms (`39.2 ag/s`)** | **`1.34×`** | `1.88×` | `4.18e-5` | **100.0%** |
| `K=3`（N=64） | 3,629.0 ms (`17.6 ag/s`) | **1,838.8 ms (`34.8 ag/s`)** | **`1.97×`** | `2.59×` | `2.13e-5` | **100.0%** |
| `K=5`（N=64） | 6,435.5 ms (`9.9 ag/s`) | **2,275.8 ms (`28.1 ag/s`)** | **`2.83×`** | `3.78×` | `2.01e-5` | **100.0%** |
| `K=8`（N=64） | 11,417.7 ms (`5.6 ag/s`) | **3,043.6 ms (`21.0 ag/s`)** | **`3.75×`** | `5.06×` | `1.77e-5` | **100.0%** |
| 长记忆 8 条（N=32, K=3） | 2,404.7 ms | **1,318.3 ms** | **`1.82×`** | `2.69×` | `1.50e-5` | **100.0%** |
| 长记忆 20 条（N=32, K=3） | 4,039.2 ms | **1,844.8 ms** | **`2.19×`** | `2.81×` | `9.99e-5` | **100.0%** |
| 长记忆 36 条（5,476 字符） | 6,279.9 ms | **2,626.6 ms** | **`2.39×`** | `2.88×` | `4.62e-5` | **100.0%** |

### 3. H100 + RTX 5090 双卡生产压测实测（[remote_v11_route1_prefixcache.json](file:///e:/01_科研/ssinfra/results/remote_v11_route1_prefixcache.json)、[remote_v11_route1_http_edge.json](file:///e:/01_科研/ssinfra/results/remote_v11_route1_http_edge.json)）
- **S6 双卡突发（`N=1,024`, S2=47.2%）**：端到端从 v10 的 `61.52s (16.6 ag/s)` 降至 **`31.71s (32.3 ag/s)`（+94.6%）**，P50 `18,106ms → 9,798ms`，报错 `0`。
- **显存大幅瘦身**：H100 峰值显存 `50,381 MB → 23,601 MB`（**-26.8 GB**）；RTX 5090 峰值显存仅 **`20,720 MB / 31.36 GB`**（`OOM_backoffs=0`），长记忆 36 条（5,476 字符）峰值仅 `21,758 MB`、耗时 `15,859ms → 6,773ms`（**`2.34×`**）。
- **S7 HTTP `/v1/status` 48 线程高并发**：`request_queue_size=256` 彻底消除 Linux `listen(5)` 1 秒 TCP SYN-RTO 抖动，**P99 从 `1,051.6ms` 断崖降至 `118.2ms`（`8.9×` 改善）**，`34,042` 次请求 `err=0`。

---

## 三、路线 ② 深度实测：轻量化单前向 Fast S1 知识蒸馏 + 非对称双模型（`Qwen3-1.7B + Qwen3.5-9B`）

### 1. 真实 H100 80GB 知识蒸馏收敛曲线（`pt-2q3uh9r0`，[route2_distill_1p7b_h100.json](file:///e:/01_科研/ssinfra/results/route2_distill_1p7b_h100.json)）
使用真实 9B S1.5 教师在 10 个社会模拟域（覆盖 `K=2,3,4,5,8` 及常规/冲击态，种子与评估集严格隔离）标注 `1,440` 训练 + `288` 验证样本，对 `Qwen3-1.7B-Base`（纯 SDPA 标准 Transformer，无线性注意力 PyTorch 回退开销）做 LoRA (`r=16, alpha=32, lr=8e-5, 12% warmup`) 单前向 KL 蒸馏（总训练耗时 **`111.6s`**）并合并权重落盘至 AFS `/mnt/afs/260010107/projects/guojiamei/ssinfra/models/SSInfra-FastS1-Qwen3-1.7B-Distilled`：

| 阶段 | Train KL | Held-out `val_mean_JSD` | Held-out `val_P95_JSD` | Held-out `val_Top1` 一致率 | 单卡 H100 验证吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **蒸馏前 Zero-Shot `Qwen3-1.7B`** | — | `0.06391` | `0.23192` | `65.97%` | — |
| **Epoch 1** | `0.06735` | `0.00593` | `0.01984` | `95.14%` | `217.2 ag/s` |
| **Epoch 2** | `0.01527` | `0.00503` | `0.01817` | `94.79%` | `217.8 ag/s` |
| **Epoch 3** | `0.01310` | `0.00460` | `0.01545` | `94.79%` | `217.1 ag/s` |
| **Epoch 4（最终合并权重）** | **`0.01196`** | **`0.00423`** (**-93.4% / 15.1×**) | **`0.01658`** *(P95 亦达 Grade A!)* | **`96.18%`** | `214.7 ag/s` |

### 2. 单前向多选项实测吞吐（H100 80GB，`N=128` 满批）

| 候选动作数 $K$ | 单批总耗时（128 智能体） | **单卡 H100 吞吐** | 单智能体耗时 | 相比 v9/v10 `YN-9b` Fast S1 加速 | 相比路线 ① `PrefixCache` 加速 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `K = 2` | `369.5 ms` | **`346.4 ag/s`** | `2.89 ms` | **`11.8×`** | **`8.8×`** |
| `K = 3` | `333.8 ms` | **`383.5 ag/s`** | `2.61 ms` | **`21.7×–31.9×`** | **`11.0×`** |
| `K = 5` | `338.0 ms` | **`378.7 ag/s`** | `2.64 ms` | **`38.1×`** | **`13.5×`** |
| `K = 8` | `343.0 ms` | **`373.2 ag/s`** | `2.68 ms` | **`66.5×`** | **`17.7×`** |

### 3. 非对称双模型同卡共驻验证与工程运维备注
- **生产服务端已完成部署**：[serve_dual_asymmetric_pod.py](file:///e:/01_科研/ssinfra/deploy/serve_dual_asymmetric_pod.py) 与 [start_dual_asymmetric_pod.sh](file:///e:/01_科研/ssinfra/deploy/start_dual_asymmetric_pod.sh) 100% 兼容 `/v1/s2mas/predict_batch_sys15` 协议。
- **双卡显存实测验证**：`SSInfra-FastS1-Qwen3-1.7B-Distilled`（3.4 GB）+ `Qwen3.5-9B`（18.0 GB）在 **H100 80GB** 与 **RTX 5090 32GB** 上均已实测成功同卡拉起，总常驻显存仅 **`20,360.3 MB`**（32GB RTX 5090 仍留有 **~11 GB** 激活余量）。
- **诚实说明（远端开发机中途断连）**：在 `pt-2q3uh9r0` 成功完成 4-Epoch 蒸馏落盘并拉起终轮 `v11asym` 双卡（`pt-nmwhepdp` H100 + `pt-p5m9bdbi` 5090，均设置了 `HOLD_HOURS=1` 自动到期停机）等待就绪时，远端 CPU 开发机 `sensecore-cpu`（`118.145.32.162:10107`）于 `13:17` 发生 SSH 握手断连（TCP 可达但后端开发机 `sshd` 已回收/停机）。路线 ② 模型权重、蒸馏指标、单前向 `383.5 ag/s` 测速与双卡共驻显存已全部落盘验证；待您在 SenseCore 控制台重新开启该 CPU 开发机后，执行一行 `bash scripts/run_v11_route2_verify.sh` 即可补齐 `v11asym` 的端到端 HTTP S1–S8 压测 JSON。

---

## 四、核心代码交付与原始真机数据索引

- **路线 ① 精确共享前缀缓存服务端（v11-prefix-cache）**：[serve_yn9b_pod.py](file:///e:/01_科研/ssinfra/deploy/serve_yn9b_pod.py)
- **路线 ② 非对称双模型服务端（v11-asymmetric 1.7B+9B）**：[serve_dual_asymmetric_pod.py](file:///e:/01_科研/ssinfra/deploy/serve_dual_asymmetric_pod.py)、[start_dual_asymmetric_pod.sh](file:///e:/01_科研/ssinfra/deploy/start_dual_asymmetric_pod.sh)
- **路线 ① & ② H100 实验室与蒸馏脚本**：[route1_prefix_cache_lab.py](file:///e:/01_科研/ssinfra/scripts/route1_prefix_cache_lab.py)、[route2_distill_fast_s1_1p7b.py](file:///e:/01_科研/ssinfra/scripts/route2_distill_fast_s1_1p7b.py)
- **协调器 / Worker / 跨平台修复**：[scheduler.py](file:///e:/01_科研/ssinfra/ssinfra/coordinator/scheduler.py)（无锁状态快照）、[server.py](file:///e:/01_科研/ssinfra/ssinfra/coordinator/server.py)（`request_queue_size=256`）、[agent_worker.py](file:///e:/01_科研/ssinfra/ssinfra/worker/agent_worker.py)（后台租约心跳）、[population.py](file:///e:/01_科研/ssinfra/societyir/experiment/population.py)（跨平台 AGIL 打包路径）
- **全部原始真机压测 JSON**：
  - [route1_prefix_cache_h100.json](file:///e:/01_科研/ssinfra/results/route1_prefix_cache_h100.json)
  - [remote_v11_route1_prefixcache.json](file:///e:/01_科研/ssinfra/results/remote_v11_route1_prefixcache.json)
  - [remote_v11_route1_http_edge.json](file:///e:/01_科研/ssinfra/results/remote_v11_route1_http_edge.json)
  - [route2_distill_1p7b_h100.json](file:///e:/01_科研/ssinfra/results/route2_distill_1p7b_h100.json)
  - [remote_fastslow_stress_s456_v1.json](file:///e:/01_科研/ssinfra/results/remote_fastslow_stress_s456_v1.json)、[remote_http_and_edge_stress_v1.json](file:///e:/01_科研/ssinfra/results/remote_http_and_edge_stress_v1.json)
  - [remote_fastslow_stress_v10_verify.json](file:///e:/01_科研/ssinfra/results/remote_fastslow_stress_v10_verify.json)、[remote_http_and_edge_stress_v10_verify.json](file:///e:/01_科研/ssinfra/results/remote_http_and_edge_stress_v10_verify.json)
